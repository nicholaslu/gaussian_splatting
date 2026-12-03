// The transport between nodes in one process: both transports for both
// message types, the subscriber-only publishing, the plug-in parameters, and
// pluginlib and the static registry finding the plug-ins.

#include <gtest/gtest.h>
#include <unistd.h>

#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "rclcpp/rclcpp.hpp"

#include "gaussian_splatting_transport/compression.hpp"
#include "gaussian_splatting_transport/static_plugin_registry.hpp"
#include "gaussian_splatting_transport/subscriber_filter.hpp"
#include "gaussian_splatting_transport/transport.hpp"

namespace gst = gaussian_splatting_transport;
using namespace std::chrono_literals;

namespace
{

gst::GaussianSplats splats(std::size_t n, float offset)
{
  gst::GaussianSplats m;
  m.header.frame_id = "map";
  m.sh_degree = 1;
  for (std::size_t i = 0; i < n; ++i) {
    const float x = offset + static_cast<float>(i) * 0.01f;
    m.means.insert(m.means.end(), {x, -x, 0.5f * x});
    m.scales.insert(m.scales.end(), {0.01f, 0.02f, 0.03f});
    m.quats.insert(m.quats.end(), {1.0f, 0.0f, 0.0f, 0.0f});
    m.opacities.push_back(0.1f * static_cast<float>(i % 10));
    m.sh_dc.insert(m.sh_dc.end(), {0.1f, 0.2f, 0.3f});
    m.sh_rest.insert(m.sh_rest.end(), 9, 0.05f);
  }
  return m;
}

gst::GaussianSplatsChunks chunks()
{
  gst::GaussianSplatsChunks m;
  m.header.frame_id = "map";
  m.session = 5;
  m.revision = 1;
  m.revision_chunks = 2;
  m.snapshot = true;
  m.ids = {1, 2};
  m.chunks = {splats(40, 0.0f), splats(25, 3.0f)};
  return m;
}

class TransportTest : public ::testing::Test
{
protected:
  static void SetUpTestSuite()
  {
    rclcpp::init(0, nullptr);
  }

  static void TearDownTestSuite()
  {
    rclcpp::shutdown();
  }

  void SetUp() override
  {
    // A topic of its own per test, so that tests in parallel do not meet.
    const auto * info = ::testing::UnitTest::GetInstance()->current_test_info();
    topic_ = std::string("gst_") + info->name() + "_" + std::to_string(::getpid());
    pub_node_ = std::make_shared<rclcpp::Node>("gst_pub_" + std::string(info->name()));
    sub_node_ = std::make_shared<rclcpp::Node>("gst_sub_" + std::string(info->name()));
    executor_.add_node(pub_node_);
    executor_.add_node(sub_node_);
  }

  void TearDown() override
  {
    executor_.remove_node(pub_node_);
    executor_.remove_node(sub_node_);
  }

  // Spins until done() or ten seconds.
  bool spinUntil(const std::function<bool()> & done)
  {
    const auto end = std::chrono::steady_clock::now() + 10s;
    while (std::chrono::steady_clock::now() < end) {
      executor_.spin_some(50ms);
      if (done()) {
        return true;
      }
    }
    return false;
  }

  // Publishes until the subscriber's matched, then once more for the
  // message the test checks.
  template<class M>
  void publishWhenMatched(const gst::Publisher<M> & pub, const std::string & transport, const M & m)
  {
    ASSERT_TRUE(
      spinUntil(
        [&] {
          return pub.getPublishers().at(transport)->get_subscription_count() > 0;
        })) << transport << " never matched";
    pub.publish(m);
  }

  std::string topic_;
  rclcpp::Node::SharedPtr pub_node_;
  rclcpp::Node::SharedPtr sub_node_;
  rclcpp::executors::SingleThreadedExecutor executor_;
};

const auto kQos = rclcpp::QoS(rclcpp::KeepAll()).reliable();

}  // namespace

TEST_F(TransportTest, PluginsAreDeclaredAndRegistered)
{
  for (const auto & declared : {
    gst::makePublisherLoader<gst::GaussianSplats>()->getDeclaredClasses(),
    gst::makePublisherLoader<gst::GaussianSplatsChunks>()->getDeclaredClasses()})
  {
    EXPECT_EQ(
      declared, (std::vector<std::string>{"gaussian_splatting_transport/compressed_pub",
        "gaussian_splatting_transport/raw_pub"}));
  }
  auto loader = gst::makeSubscriberLoader<gst::GaussianSplatsChunks>();
  EXPECT_EQ(
    loader->createSharedInstance("gaussian_splatting_transport/compressed_sub")->getDataType(),
    "gaussian_splatting_msgs/msg/CompressedGaussianSplatsChunks");
  auto from_registry = gst::createStaticSubscriberPlugin<gst::GaussianSplats>(
    "gaussian_splatting_transport/compressed_sub");
  ASSERT_TRUE(from_registry);
  EXPECT_EQ(from_registry->getDataType(), "gaussian_splatting_msgs/msg/CompressedGaussianSplats");
  EXPECT_FALSE(
    gst::createStaticSubscriberPlugin<gst::GaussianSplats>("gaussian_splatting_transport/x_sub"));
}

TEST_F(TransportTest, ChunksArriveThroughBothTransports)
{
  gst::ChunksTransport transport(pub_node_);
  auto pub = transport.advertise(topic_, kQos);
  ASSERT_EQ(pub.getPublishers().size(), 2u);
  EXPECT_EQ(pub.getPublishers().at("raw")->get_topic_name(), "/" + topic_);
  EXPECT_EQ(pub.getPublishers().at("compressed")->get_topic_name(), "/" + topic_ + "/compressed");
  EXPECT_EQ(pub.getNumSubscribers(), 0u);

  pub_node_->set_parameter(rclcpp::Parameter(topic_ + ".compressed.format",
    "float32-shuffle-zstd"));

  gst::ChunksTransport sub_transport(sub_node_);
  std::vector<gst::GaussianSplatsChunks::ConstSharedPtr> raw;
  std::vector<gst::GaussianSplatsChunks::ConstSharedPtr> compressed;
  auto raw_sub = sub_transport.subscribe(
    topic_, kQos, [&](const auto & m) {raw.push_back(m);}, "raw");
  auto compressed_sub = sub_transport.subscribe(
    topic_, kQos, [&](const auto & m) {compressed.push_back(m);}, "compressed");
  EXPECT_EQ(compressed_sub.getTopic(), "/" + topic_ + "/compressed");
  EXPECT_EQ(compressed_sub.getTransport(), "compressed");

  const auto m = chunks();
  ASSERT_TRUE(spinUntil([&] {return pub.getNumSubscribers() == 2;}));
  pub.publish(m);
  ASSERT_TRUE(spinUntil([&] {return raw.size() == 1 && compressed.size() == 1;}));
  EXPECT_EQ(*raw[0], m);
  EXPECT_EQ(*compressed[0], m);  // lossless
}

TEST_F(TransportTest, LossySplatsThroughSubscriberFilter)
{
  gst::SplatsTransport transport(pub_node_);
  auto pub = transport.advertise(topic_, kQos);
  std::vector<gst::GaussianSplats::ConstSharedPtr> received;
  gst::SplatsSubscriberFilter filter(sub_node_, topic_, "compressed", kQos);
  filter.registerCallback(
    std::function<void(const gst::GaussianSplats::ConstSharedPtr &)>(
      [&](const gst::GaussianSplats::ConstSharedPtr & m) {received.push_back(m);}));

  const auto m = splats(100, 1.0f);
  publishWhenMatched(pub, "compressed", m);
  ASSERT_TRUE(spinUntil([&] {return received.size() == 1;}));
  EXPECT_EQ(received[0]->header, m.header);
  EXPECT_EQ(received[0]->means.size(), m.means.size());
  EXPECT_EQ(received[0]->sh_rest.size(), m.sh_rest.size());
  EXPECT_NE(received[0]->means, m.means);  // lossy and reordered
}

TEST_F(TransportTest, OnlySubscribedTransportsPublish)
{
  gst::ChunksTransport transport(pub_node_);
  auto pub = transport.advertise(topic_, kQos);
  // Counts what reaches each wire topic directly.
  int raw = 0;
  int compressed = 0;
  auto raw_sub = sub_node_->create_subscription<gst::GaussianSplatsChunks>(
    topic_, kQos, [&](gst::GaussianSplatsChunks::ConstSharedPtr) {++raw;});
  publishWhenMatched(pub, "raw", chunks());
  ASSERT_TRUE(spinUntil([&] {return raw == 1;}));

  auto compressed_sub = sub_node_->create_subscription<gst::CompressedGaussianSplatsChunks>(
    topic_ + "/compressed", kQos,
    [&](gst::CompressedGaussianSplatsChunks::ConstSharedPtr) {++compressed;});
  // Nothing was sent on the compressed topic while it had no subscriber; a
  // message published now goes to both.
  publishWhenMatched(pub, "compressed", chunks());
  ASSERT_TRUE(spinUntil([&] {return raw == 2 && compressed == 1;}));
  executor_.spin_some(200ms);
  EXPECT_EQ(compressed, 1);
}

TEST_F(TransportTest, EnablePubPluginsChoosesTransports)
{
  pub_node_->declare_parameter(
    topic_ + ".enable_pub_plugins", std::vector<std::string>{"compressed"});
  gst::ChunksTransport transport(pub_node_);
  auto pub = transport.advertise(topic_, kQos);
  ASSERT_EQ(pub.getPublishers().size(), 1u);
  EXPECT_EQ(pub.getPublishers().count("compressed"), 1u);

  pub_node_->declare_parameter(
    topic_ + "_none.enable_pub_plugins", std::vector<std::string>{"nonexistent"});
  EXPECT_THROW(transport.advertise(topic_ + "_none", kQos), gst::Exception);
}

TEST_F(TransportTest, CompressedParametersRefuseWhatTheCodecWould)
{
  gst::SplatsTransport transport(pub_node_);
  auto pub = transport.advertise(topic_, kQos);
  const std::string p = topic_ + ".compressed.";
  EXPECT_EQ(pub_node_->get_parameter(p + "format").as_string(), "int-step-zstd");
  EXPECT_EQ(pub_node_->get_parameter(p + "int_step.position_bits").as_int(), 12);

  auto set = [&](const rclcpp::Parameter & parameter) {
      return pub_node_->set_parameter(parameter).successful;
    };
  EXPECT_FALSE(set(rclcpp::Parameter(p + "format", "png")));
  EXPECT_FALSE(set(rclcpp::Parameter(p + "int_step.rotation_bits", 10)));
  EXPECT_FALSE(set(rclcpp::Parameter(p + "int_step.dc_step", 0.0)));
  EXPECT_FALSE(set(rclcpp::Parameter(p + "int_step.zstd_level", 1000)));
  EXPECT_TRUE(set(rclcpp::Parameter(p + "int_step.sh_step", 0.0625)));
  EXPECT_TRUE(set(rclcpp::Parameter(p + "format", "float32-shuffle-zstd")));
  EXPECT_EQ(pub_node_->get_parameter(p + "format").as_string(), "float32-shuffle-zstd");
  // A parameter of the same shape elsewhere is not this plug-in's business.
  pub_node_->declare_parameter("unrelated.compressed.format", "x");
  EXPECT_TRUE(set(rclcpp::Parameter("unrelated.compressed.format", "png")));
}
