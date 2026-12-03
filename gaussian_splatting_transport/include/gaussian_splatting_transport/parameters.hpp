#pragma once

#include <string>

#include "rclcpp/node.hpp"

namespace gaussian_splatting_transport
{

// The prefix of the parameters that belong to a topic: the topic relative to
// the node's namespace, with dots for slashes. "/ns/splats/compressed" on a
// node in /ns is "splats.compressed"; a topic outside the namespace keeps its
// whole name, "/map/splats" being "map.splats".
//
// point_cloud_transport cuts the namespace's length off the front whether or
// not the topic starts with it; this checks.
inline std::string parameterPrefix(const rclcpp::Node & node, const std::string & topic)
{
  const std::string ns = node.get_effective_namespace();
  std::string name = topic;
  if (ns != "/" && name.compare(0, ns.size(), ns) == 0 &&
    (name.size() == ns.size() || name[ns.size()] == '/'))
  {
    name = name.substr(ns.size());
  }
  while (!name.empty() && name.front() == '/') {
    name.erase(0, 1);
  }
  for (char & c : name) {
    if (c == '/') {
      c = '.';
    }
  }
  return name;
}

}  // namespace gaussian_splatting_transport
