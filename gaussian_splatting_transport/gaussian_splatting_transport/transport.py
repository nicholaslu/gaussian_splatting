"""
The transport for rclpy nodes.

Publisher and Subscriber behave as their C++ counterparts do, with the same
topics and parameters, so that either side of a link may be Python or C++:

- raw publishes the plain message on <topic>;
- compressed publishes CompressedGaussianSplats or
  CompressedGaussianSplatsChunks on <topic>/compressed;
- publish() hands a message only to the transports whose topics have
  subscribers;
- <topic>.enable_pub_plugins lists the transports to publish through, and
  <topic>.compressed.* holds the compressed transport's settings (see
  compressed_transport.hpp);
- <topic> is resolved with the node's remappings, so remapping it moves every
  transport's topic, and the parameters follow the resolved name.

They are written on rclpy rather than bound from C++. point_cloud_transport_py
binds the C++ publisher instead, which runs a second, C++ node with its own
executor thread inside the Python process and serialises every message to hand
it across; here the node is the caller's own and the only copies are the
codec's. The price is that only this package's two transports exist in
Python.
"""

from rcl_interfaces.msg import IntegerRange
from rcl_interfaces.msg import ParameterDescriptor
from rcl_interfaces.msg import SetParametersResult
from rclpy.exceptions import ParameterAlreadyDeclaredException

from .compression import COMPRESSED_TYPES
from .compression import CompressionOptions
from .compression import compress
from .compression import decompress

PACKAGE = 'gaussian_splatting_transport'
TRANSPORTS = ('raw', 'compressed')

# Parameter names under <topic>.compressed, and the CompressionOptions field
# each sets.
_COMPRESSED_PARAMETERS = {
    'format': 'format',
    'int_step.position_bits': 'position_bits',
    'int_step.rotation_bits': 'rotation_bits',
    'int_step.dc_step': 'dc_step',
    'int_step.sh_step': 'sh_step',
    'int_step.zstd_level': 'int_step_zstd_level',
    'float32_shuffle.zstd_level': 'float32_shuffle_zstd_level',
}

_DESCRIPTIONS = {
    'format': ('Payload format: int-step-zstd (lossy, about 8 times smaller) or '
               'float32-shuffle-zstd (lossless, about 1.2 times smaller)', None),
    'int_step.position_bits': (
        'int-step-zstd: fractional bits of the positions (12 is steps of 1/4096 m)', (0, 30)),
    'int_step.rotation_bits': ('int-step-zstd: magnitude bits per rotation component', (1, 9)),
    'int_step.dc_step': ('int-step-zstd: step of the degree-0 SH coefficients', None),
    'int_step.sh_step': ('int-step-zstd: step of the higher SH coefficients', None),
    'int_step.zstd_level': ('int-step-zstd: zstd compression level', None),
    'float32_shuffle.zstd_level': ('float32-shuffle-zstd: zstd compression level', None),
}


def parameter_prefix(node, topic):
    """
    Return the prefix of a topic's parameters, as C++'s parameterPrefix does.

    The topic relative to the node's namespace, with dots for slashes:
    "/ns/splats/compressed" on a node in /ns is "splats.compressed".
    """
    ns = node.get_namespace()
    name = topic
    if ns != '/' and name.startswith(ns) and (len(name) == len(ns) or name[len(ns)] == '/'):
        name = name[len(ns):]
    return name.lstrip('/').replace('/', '.')


def _declare(node, name, value, descriptor):
    try:
        return node.declare_parameter(name, value, descriptor).value
    except ParameterAlreadyDeclaredException:
        return node.get_parameter(name).value


class Publisher:
    """
    Publishes GaussianSplats or GaussianSplatsChunks through the transports.

        pub = Publisher(node, GaussianSplatsChunks, 'splat_chunks', qos)
        pub.publish(msg)
    """

    def __init__(self, node, msg_type, topic, qos_profile, *, callback_group=None):
        if msg_type not in COMPRESSED_TYPES:
            raise TypeError(f'no transport for {msg_type.__name__}')
        self._node = node
        self._msg_type = msg_type
        self._topic = node.resolve_topic_name(topic)
        self._prefix = parameter_prefix(node, self._topic)
        self._parameters_callback = None

        enable = self._prefix + '.enable_pub_plugins'
        enabled = _declare(
            node, enable, [f'{PACKAGE}/{t}' for t in TRANSPORTS],
            ParameterDescriptor(description=f'Transports to publish {self._topic} through'))
        names = set()
        for name in enabled:
            short = name[len(PACKAGE) + 1:] if name.startswith(PACKAGE + '/') else name
            if short in TRANSPORTS:
                names.add(short)
            else:
                node.get_logger().error(
                    f'{enable} names {name}, which is not a transport Python has')
        if not names:
            raise RuntimeError(f'{enable} names no transport for {self._topic}')

        self._publishers = {}
        if 'raw' in names:
            self._publishers['raw'] = node.create_publisher(
                msg_type, self._topic, qos_profile, callback_group=callback_group)
        if 'compressed' in names:
            self._declare_compressed_parameters()
            self._publishers['compressed'] = node.create_publisher(
                COMPRESSED_TYPES[msg_type], self._topic + '/compressed', qos_profile,
                callback_group=callback_group)

    @property
    def topic_name(self):
        """The base topic, fully qualified."""
        return self._topic

    @property
    def publishers(self):
        """Each transport's rclpy publisher, by transport name."""
        return dict(self._publishers)

    def get_subscription_count(self):
        """Return the subscriber count over all transports."""
        return sum(p.get_subscription_count() for p in self._publishers.values())

    def compression_options(self):
        """Return the compressed transport's settings as its parameters hold them now."""
        options = CompressionOptions()
        for name, field in _COMPRESSED_PARAMETERS.items():
            full = f'{self._prefix}.compressed.{name}'
            if self._node.has_parameter(full):
                setattr(options, field, self._node.get_parameter(full).value)
        return options

    def publish(self, msg):
        """Publish on every transport whose topic has subscribers."""
        raw = self._publishers.get('raw')
        if raw is not None and raw.get_subscription_count() > 0:
            raw.publish(msg)
        compressed = self._publishers.get('compressed')
        if compressed is not None and compressed.get_subscription_count() > 0:
            try:
                wire = compress(msg, self.compression_options())
            except (ValueError, TypeError) as e:
                self._node.get_logger().error(
                    f'Transport compressed cannot encode a message for '
                    f'{self._topic}/compressed: {e}')
                return
            compressed.publish(wire)

    def destroy(self):
        """Destroy the transports' publishers."""
        for p in self._publishers.values():
            self._node.destroy_publisher(p)
        self._publishers = {}
        if self._parameters_callback is not None:
            self._node.remove_on_set_parameters_callback(self._parameters_callback)
            self._parameters_callback = None

    def _declare_compressed_parameters(self):
        defaults = CompressionOptions()
        for name, field in _COMPRESSED_PARAMETERS.items():
            description, int_range = _DESCRIPTIONS[name]
            descriptor = ParameterDescriptor(description=description)
            if int_range is not None:
                descriptor.integer_range = [
                    IntegerRange(from_value=int_range[0], to_value=int_range[1], step=1)]
            _declare(node=self._node, name=f'{self._prefix}.compressed.{name}',
                     value=getattr(defaults, field), descriptor=descriptor)
        self._parameters_callback = self._check_compressed_parameters
        self._node.add_on_set_parameters_callback(self._parameters_callback)

    def _check_compressed_parameters(self, parameters):
        # Refuses what the codec would refuse, as the C++ plug-in does.
        prefix = f'{self._prefix}.compressed.'
        options = self.compression_options()
        ours = False
        for p in parameters:
            field = _COMPRESSED_PARAMETERS.get(p.name[len(prefix):]) \
                if p.name.startswith(prefix) else None
            if field is not None:
                setattr(options, field, p.value)
                ours = True
        if ours:
            try:
                options.check()
            except (ValueError, TypeError, OverflowError) as e:
                return SetParametersResult(successful=False, reason=str(e))
        return SetParametersResult(successful=True)


class Subscriber:
    """
    Subscribes to GaussianSplats or GaussianSplatsChunks through one transport.

    The callback receives plain messages whichever transport carried them; a
    message that does not decode is reported and dropped.

        sub = Subscriber(node, GaussianSplatsChunks, 'splat_chunks', callback, qos,
                         transport='compressed')
    """

    def __init__(self, node, msg_type, topic, callback, qos_profile, transport='raw', *,
                 callback_group=None):
        if msg_type not in COMPRESSED_TYPES:
            raise TypeError(f'no transport for {msg_type.__name__}')
        self._node = node
        self._callback = callback
        self._transport = transport
        topic = node.resolve_topic_name(topic)
        if transport == 'raw':
            self._subscription = node.create_subscription(
                msg_type, topic, callback, qos_profile, callback_group=callback_group)
        elif transport == 'compressed':
            self._subscription = node.create_subscription(
                COMPRESSED_TYPES[msg_type], topic + '/compressed', self._decode, qos_profile,
                callback_group=callback_group)
        else:
            raise ValueError(f'"{transport}" is not a transport Python has; '
                             f'it has {", ".join(TRANSPORTS)}')

    @property
    def topic_name(self):
        """The topic the transport subscribes to, fully qualified."""
        return self._subscription.topic_name

    @property
    def transport(self):
        """The transport's name."""
        return self._transport

    @property
    def subscription(self):
        """The rclpy subscription."""
        return self._subscription

    def destroy(self):
        """Destroy the subscription."""
        if self._subscription is not None:
            self._node.destroy_subscription(self._subscription)
            self._subscription = None

    def _decode(self, wire):
        try:
            msg = decompress(wire)
        except (ValueError, TypeError) as e:
            self._node.get_logger().error(
                f'Transport compressed cannot decode a message on {self.topic_name}: {e}')
            return
        self._callback(msg)
