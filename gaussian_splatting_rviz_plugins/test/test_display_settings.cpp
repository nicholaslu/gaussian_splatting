// The settings of both displays as .rviz files hold them: files written before
// they were renamed and regrouped, files written now, and files with both. The
// displays are not initialized, which needs a window, so Topic is left alone:
// changing it subscribes.

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include <QCoreApplication>
#include <QString>
#include <QStringList>

#include "gaussian_splatting_rviz_plugins/gaussian_splatting_chunk_display.hpp"
#include "gaussian_splatting_rviz_plugins/gaussian_splatting_display.hpp"
#include "rviz_common/config.hpp"
#include "rviz_common/display.hpp"
#include "rviz_common/properties/property.hpp"
#include "rviz_common/yaml_config_reader.hpp"
#include "rviz_common/yaml_config_writer.hpp"

namespace
{

using rviz_common::properties::Property;

int failures = 0;

void check(bool ok, const std::string & what)
{
  if (!ok) {
    ++failures;
    std::printf("FAIL: %s\n", what.c_str());
  }
}

// Every setting of the old layout, away from its default.
const char kOld[] =
  "Offscreen Rendering:\n"
  "  Value: false\n"
  "  Render Scale: 0.5\n"
  "  Antialiasing: 4x MSAA\n"
  "  Precision: 8-bit\n"
  "  Upscaling: Bilinear\n"
  "  Static Refresh Interval: 2.5\n"
  "Sigma Radius: 2.5\n"
  "Visibility Culling:\n"
  "  Value: false\n"
  "  Minimum Screen Radius: 0.75\n"
  "  Minimum Contribution: 0.125\n"
  "Incremental Preparation:\n"
  "  Value: false\n"
  "  Colour Refresh: Every frame\n"
  "Training Focal Length: 1234\n"
  "Exposure: -1.5\n"
  "Tone Mapping: Clip\n"
  "HDR Output: false\n";

struct Expected
{
  const char * path;
  const char * value;
};

const std::vector<Expected> kLoaded = {
  {"Render Scale", "0.5"},
  {"Render Scale/Upscaling", "Bilinear"},
  {"Training Focal Length", "1234"},
  {"HDR/Exposure", "-1.5"},
  {"HDR/Tone Mapping", "Clip"},
  {"HDR/HDR Output", "false"},
  {"Advanced/Splat Cutoff", "2.5"},
  {"Advanced/Skip Unseen Splats", "false"},
  {"Advanced/Skip Unseen Splats/Skip Small Splats", "0.75"},
  {"Advanced/Skip Unseen Splats/Skip Faint Splats", "0.125"},
  {"Advanced/Smooth Camera Motion", "false"},
  {"Advanced/Smooth Camera Motion/Update Colors", "Every Frame"},
  {"Advanced/Edge Antialiasing", "4x MSAA"},
  {"Advanced/Color Precision", "8-bit"},
  {"Advanced/Idle Update Interval", "2.5"},
};

const std::vector<Expected> kDefaults = {
  {"Render Scale", "1"},
  {"Render Scale/Upscaling", "MetalFX"},
  {"Training Focal Length", "0"},
  {"HDR/Exposure", "0"},
  {"HDR/Tone Mapping", "Smooth"},
  {"HDR/HDR Output", "true"},
  {"Advanced/Splat Cutoff", "3"},
  {"Advanced/Skip Unseen Splats", "true"},
  {"Advanced/Skip Unseen Splats/Skip Small Splats", "0"},
  {"Advanced/Skip Unseen Splats/Skip Faint Splats", "0"},
  {"Advanced/Smooth Camera Motion", "true"},
  {"Advanced/Smooth Camera Motion/Update Colors", "Every Other Frame"},
  {"Advanced/Edge Antialiasing", "Off"},
  {"Advanced/Color Precision", "16-bit"},
  {"Advanced/Idle Update Interval", "0.5"},
};

const char * const kOldNames[] = {
  "Offscreen Rendering", "Sigma Radius", "Visibility Culling", "Minimum Screen Radius",
  "Minimum Contribution", "Incremental Preparation", "Colour Refresh", "Static Refresh Interval",
  "Shoulder", "Half float"};

Property * find(Property * property, const QString & path)
{
  for (const QString & name : path.split("/")) {
    Property * next = nullptr;
    for (int i = 0; property && i < property->numChildren(); ++i) {
      if (property->childAt(i)->getName() == name) {
        next = property->childAt(i);
      }
    }
    property = next;
  }
  return property;
}

void load(rviz_common::Display & display, const std::string & yaml)
{
  rviz_common::YamlConfigReader reader;
  rviz_common::Config config;
  reader.readString(config, QString::fromStdString(yaml));
  check(!reader.error(), "reading the test's YAML");
  display.load(config);
}

std::string save(const rviz_common::Display & display)
{
  rviz_common::Config config;
  display.save(config);
  rviz_common::YamlConfigWriter writer;
  return writer.writeString(config).toStdString();
}

void expect(
  rviz_common::Display & display, const std::vector<Expected> & values, const std::string & when)
{
  for (const Expected & e : values) {
    Property * property = find(&display, e.path);
    if (!property) {
      // Only in builds whose RViz can give the window extended range.
      check(std::string(e.path) == "HDR/HDR Output", when + ": no setting " + e.path);
      continue;
    }
    const std::string value = property->getValue().toString().toStdString();
    check(value == e.value, when + ": " + e.path + " is " + value + ", not " + e.value);
  }
}

template<class DisplayType>
void test(const std::string & name)
{
  {
    DisplayType display;
    expect(display, kDefaults, name + ", defaults");
    load(display, "Exposure: 1\n");
    expect(display, {{"HDR/Exposure", "1"}, {"Render Scale", "1"}}, name + ", one old setting");
  }

  DisplayType old;
  load(old, kOld);
  expect(old, kLoaded, name + ", old file");

  // Saved under the new names only, hidden settings included, and read back.
  const std::string saved = save(old);
  for (const char * old_name : kOldNames) {
    check(saved.find(old_name) == std::string::npos, name + ": saved the old name " + old_name);
  }
  DisplayType again;
  load(again, saved);
  expect(again, kLoaded, name + ", saved and loaded");
  check(save(again) == saved, name + ": saving again gives another file");

  // Whichever comes first in the file, the new name counts.
  const std::string both =
    "Render Scale:\n  Value: 0.75\n"
    "HDR:\n  Tone Mapping: Smooth\n"
    "Advanced:\n"
    "  Splat Cutoff: 3.5\n"
    "  Skip Unseen Splats:\n    Value: true\n"
    "  Edge Antialiasing: 2x MSAA\n";
  const std::vector<Expected> expected = {
    {"Render Scale", "0.75"}, {"HDR/Tone Mapping", "Smooth"}, {"Advanced/Splat Cutoff", "3.5"},
    {"Advanced/Skip Unseen Splats", "true"}, {"Advanced/Edge Antialiasing", "2x MSAA"},
    // Not in the file under a new name.
    {"Advanced/Skip Unseen Splats/Skip Small Splats", "0.75"}, {"HDR/Exposure", "-1.5"},
    {"Render Scale/Upscaling", "Bilinear"}};
  for (const std::string & yaml : {both + kOld, kOld + both}) {
    DisplayType display;
    load(display, yaml);
    expect(display, expected, name + ", old and new names");
  }

  // Every old option text.
  const Expected options[] = {
    {"Off", "After Sorting"}, {"Half per frame", "Every Other Frame"},
    {"Every frame", "Every Frame"}};
  for (const Expected & option : options) {
    DisplayType display;
    load(display, std::string("Incremental Preparation:\n  Colour Refresh: ") + option.path + "\n");
    expect(
      display, {{"Advanced/Smooth Camera Motion/Update Colors", option.value}},
      name + ", old option");
  }
  DisplayType display;
  load(display,
    "Tone Mapping: Shoulder\nOffscreen Rendering:\n  Precision: Half float\n"
    "  Antialiasing: Off\n");
  expect(
    display, {{"HDR/Tone Mapping", "Smooth"}, {"Advanced/Color Precision", "16-bit"},
      {"Advanced/Edge Antialiasing", "Off"}}, name + ", old options");
}

}  // namespace

int main(int argc, char ** argv)
{
  QCoreApplication app(argc, argv);
  test<gaussian_splatting_rviz_plugins::GaussianSplattingDisplay>("GaussianSplatting");
  test<gaussian_splatting_rviz_plugins::GaussianSplattingChunkDisplay>("GaussianSplattingChunks");
  std::printf(failures ? "%d failed\n" : "passed\n", failures);
  return failures ? 1 : 0;
}
