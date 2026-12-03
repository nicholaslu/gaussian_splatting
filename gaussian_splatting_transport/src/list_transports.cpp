// Copyright (c) 2023, Czech Technical University in Prague
// Copyright (c) 2019, paplhjak
// Copyright (c) 2009, Willow Garage, Inc.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//    * Redistributions of source code must retain the above copyright
//      notice, this list of conditions and the following disclaimer.
//
//    * Redistributions in binary form must reproduce the above copyright
//      notice, this list of conditions and the following disclaimer in the
//      documentation and/or other materials provided with the distribution.
//
//    * Neither the name of the copyright holder nor the names of its
//      contributors may be used to endorse or promote products derived from
//      this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
//
// Adapted from point_cloud_transport's src/list_transports.cpp: both message
// types, and the static registry beside pluginlib.
//
// Lists the transports installed for GaussianSplats and GaussianSplatsChunks,
// and whether their plug-ins load.

#include <iostream>
#include <map>
#include <string>

#include "pluginlib/exceptions.hpp"

#include "gaussian_splatting_transport/loaders.hpp"
#include "gaussian_splatting_transport/static_plugin_registry.hpp"

namespace gst = gaussian_splatting_transport;

namespace
{

struct Status
{
  std::string package;
  std::string publisher;   // empty: none declared
  std::string subscriber;  // empty: none declared or registered
};

template<class Loader>
std::string tryCreate(Loader & loader, const std::string & lookup_name)
{
  try {
    loader.createUniqueInstance(lookup_name);
    return "loads";
  } catch (const pluginlib::LibraryLoadException & e) {
    return std::string("library does not load: ") + e.what();
  } catch (const pluginlib::CreateClassException & e) {
    return std::string("cannot be created: ") + e.what();
  } catch (const pluginlib::PluginlibException & e) {
    return e.what();
  }
}

template<class M>
bool list(const char * type)
{
  auto pub_loader = gst::makePublisherLoader<M>();
  auto sub_loader = gst::makeSubscriberLoader<M>();
  std::map<std::string, Status> transports;
  for (const auto & lookup_name : pub_loader->getDeclaredClasses()) {
    Status & s = transports[gst::transportFromLookupName(lookup_name)];
    s.package = pub_loader->getClassPackage(lookup_name);
    s.publisher = tryCreate(*pub_loader, lookup_name);
  }
  for (const auto & lookup_name : sub_loader->getDeclaredClasses()) {
    Status & s = transports[gst::transportFromLookupName(lookup_name)];
    s.package = sub_loader->getClassPackage(lookup_name);
    s.subscriber = tryCreate(*sub_loader, lookup_name);
  }
  for (const auto & lookup_name : gst::staticSubscriberPluginNames<M>()) {
    Status & s = transports[gst::transportFromLookupName(lookup_name)];
    if (s.subscriber.empty()) {
      s.subscriber = "linked in (static registry)";
    }
  }

  bool ok = true;
  std::cout << type << ":\n";
  for (const auto & [name, s] : transports) {
    std::cout << "  " << name << (s.package.empty() ? "" : " (" + s.package + ")") << "\n"
              << "    publisher:  " << (s.publisher.empty() ? "none" : s.publisher) << "\n"
              << "    subscriber: " << (s.subscriber.empty() ? "none" : s.subscriber) << "\n";
    ok = ok && (s.publisher.empty() || s.publisher == "loads") &&
      (s.subscriber.empty() || s.subscriber == "loads" ||
      s.subscriber.rfind("linked in", 0) == 0);
  }
  return ok;
}

}  // namespace

int main()
{
  bool ok = list<gst::GaussianSplats>("gaussian_splatting_msgs/msg/GaussianSplats");
  ok = list<gst::GaussianSplatsChunks>("gaussian_splatting_msgs/msg/GaussianSplatsChunks") && ok;
  return ok ? 0 : 1;
}
