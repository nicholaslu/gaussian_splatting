"""
The Python transport, alone and against the C++ one.

The C++ side is the republish node: Python publishes, republish decodes what
Python encoded and encodes again, and Python decodes what C++ encoded. Both
directions use the lossless format so that the messages must come back equal.
"""

import array
import os
import random
import subprocess
import time

from ament_index_python.packages import get_package_prefix
from gaussian_splatting_msgs.msg import GaussianSplats
from gaussian_splatting_msgs.msg import GaussianSplatsChunks
import gaussian_splatting_transport as gst
import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import HistoryPolicy
from rclpy.qos import QoSProfile
from rclpy.qos import ReliabilityPolicy
from rclpy.serialization import deserialize_message
from rclpy.serialization import serialize_message

QOS = QoSProfile(history=HistoryPolicy.KEEP_ALL, reliability=ReliabilityPolicy.RELIABLE)


def splats(n, seed, sh_degree=3, type_=0):
    rng = random.Random(seed)
    m = GaussianSplats()
    m.header.frame_id = 'map'
    m.header.stamp.sec = seed
    m.type = type_
    m.sh_degree = sh_degree
    m.color_encoding = GaussianSplats.COLOR_ENCODING_HLG
    m.reference_white_nits = 180.0
    m.color_primaries = GaussianSplats.COLOR_PRIMARIES_P3_D65
    scales = 3 if type_ == 0 else 2
    rest = 3 * ((sh_degree + 1) ** 2 - 1)

    def floats(k, scale):
        return array.array('f', (rng.gauss(0.0, scale) for _ in range(k)))

    m.means = floats(3 * n, 3.0)
    m.scales = array.array('f', (abs(v) + 1e-4 for v in floats(scales * n, 0.02)))
    m.quats = floats(4 * n, 1.0)
    m.opacities = floats(n, 0.5)
    m.sh_dc = floats(3 * n, 1.0)
    m.sh_rest = floats(rest * n, 0.3)
    return m


def chunks(seed):
    m = GaussianSplatsChunks()
    m.header.frame_id = 'map'
    m.session = 9
    m.revision = 2
    m.revision_chunks = 3
    m.snapshot = False
    m.ids = [4, 5]
    m.chunks = [splats(60, seed), splats(17, seed + 1, sh_degree=1, type_=1)]
    m.removed_ids = [6]
    return m


LOSSLESS = gst.CompressionOptions(format=gst.FLOAT32_SHUFFLE_ZSTD)


def as_received(m):
    """Return m as a subscriber gets it: rclpy holds eps2d as a double until then."""
    return deserialize_message(serialize_message(m), type(m))


def test_compress_round_trip():
    m = chunks(1)
    assert gst.decompress(gst.compress(m, LOSSLESS)) == m
    lossy = gst.decompress(gst.compress(m))
    assert lossy.ids == m.ids and lossy.removed_ids == m.removed_ids
    assert [len(c.sh_rest) for c in lossy.chunks] == [len(c.sh_rest) for c in m.chunks]
    assert lossy.chunks[0].means != m.chunks[0].means
    empty = GaussianSplatsChunks(session=1, revision=1, snapshot=True)
    assert gst.decompress(gst.compress(empty)) == empty


def test_compress_rejects_malformed():
    m = splats(10, 2)
    m.opacities = m.opacities[:-1]
    with pytest.raises(ValueError):
        gst.compress(m)
    wire = gst.compress(splats(10, 3))
    wire.data = wire.data[:-5]
    with pytest.raises(gst.CodecError):
        gst.decompress(wire)
    wire = gst.compress(splats(10, 3))
    wire.format = 'png'
    with pytest.raises(ValueError):
        gst.decompress(wire)
    with pytest.raises(ValueError):
        gst.CompressionOptions(rotation_bits=10).check()


@pytest.fixture
def node():
    rclpy.init()
    n = rclpy.create_node(f'gst_python_test_{os.getpid()}')
    executor = SingleThreadedExecutor()
    executor.add_node(n)
    yield n, executor
    executor.remove_node(n)
    n.destroy_node()
    rclpy.shutdown()


def spin_until(executor, done, publish=None, timeout=15.0):
    end = time.monotonic() + timeout
    last = 0.0
    while time.monotonic() < end:
        if publish is not None and time.monotonic() - last > 0.5:
            publish()
            last = time.monotonic()
        executor.spin_once(timeout_sec=0.05)
        if done():
            return True
    return False


def test_parameters(node):
    n, _ = node
    topic = f'gst_py_params_{os.getpid()}'
    pub = gst.Publisher(n, GaussianSplats, topic, QOS)
    prefix = f'{topic}.compressed.'
    assert n.get_parameter(prefix + 'format').value == gst.INT_STEP_ZSTD
    assert n.get_parameter(f'{topic}.enable_pub_plugins').value == [
        'gaussian_splatting_transport/raw', 'gaussian_splatting_transport/compressed']

    def ok(name, value):
        return n.set_parameters([Parameter(prefix + name, value=value)])[0].successful

    assert not ok('format', 'png')
    assert not ok('int_step.rotation_bits', 10)
    assert not ok('int_step.dc_step', 0.0)
    assert not ok('int_step.zstd_level', 1000)
    assert ok('int_step.sh_step', 0.0625)
    assert ok('format', gst.FLOAT32_SHUFFLE_ZSTD)
    assert pub.compression_options().format == gst.FLOAT32_SHUFFLE_ZSTD
    assert pub.compression_options().sh_step == 0.0625
    pub.destroy()


def test_python_to_python(node):
    n, executor = node
    topic = f'gst_py_loop_{os.getpid()}'
    pub = gst.Publisher(n, GaussianSplatsChunks, topic, QOS)
    n.set_parameters([Parameter(f'{topic}.compressed.format', value=gst.FLOAT32_SHUFFLE_ZSTD)])
    got = {'raw': [], 'compressed': []}
    subs = [gst.Subscriber(n, GaussianSplatsChunks, topic, got[t].append, QOS, transport=t)
            for t in ('raw', 'compressed')]
    assert subs[1].topic_name == f'/{topic}/compressed'
    m = chunks(4)
    assert spin_until(executor, lambda: pub.get_subscription_count() == 2)
    pub.publish(m)
    assert spin_until(executor, lambda: got['raw'] and got['compressed'])
    assert got['raw'][0] == as_received(m)
    assert got['compressed'][0] == as_received(m)


def test_python_and_cpp(node):
    """Python encodes for C++ to decode, and decodes what C++ encoded."""
    n, executor = node
    base = f'gst_py_cpp_{os.getpid()}'
    pub = gst.Publisher(n, GaussianSplatsChunks, base + '_in', QOS)
    n.set_parameters([Parameter(f'{base}_in.compressed.format',
                                value=gst.FLOAT32_SHUFFLE_ZSTD)])
    got = {'raw': [], 'compressed': []}
    subs = [gst.Subscriber(n, GaussianSplatsChunks, base + '_out', got[t].append, QOS,
                           transport=t)
            for t in ('raw', 'compressed')]
    assert subs

    republish = os.path.join(
        get_package_prefix('gaussian_splatting_transport'), 'lib',
        'gaussian_splatting_transport', 'republish')
    process = subprocess.Popen([
        republish, '--ros-args', '-r', f'__node:=gst_republish_{os.getpid()}',
        '-p', 'type:=chunks', '-p', 'in_transport:=compressed',
        '-p', f'{base}_out.compressed.format:={gst.FLOAT32_SHUFFLE_ZSTD}',
        '-r', f'in:={base}_in', '-r', f'out:={base}_out'])
    try:
        m = chunks(7)
        assert spin_until(executor, lambda: got['raw'] and got['compressed'],
                          publish=lambda: pub.publish(m), timeout=30.0), \
            'nothing came back through republish'
        # Only the compressed topic reached republish: it subscribes to no other.
        assert pub.publishers['raw'].get_subscription_count() == 0
        assert got['raw'][0] == as_received(m)
        assert got['compressed'][0] == as_received(m)
    finally:
        process.terminate()
        process.wait(timeout=10)
