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
// Adapted from point_cloud_transport's src/static_plugin_registry.cpp (the
// point_cloud_transport fork), templated on the message type and seeded with
// both of this package's subscribers.

#include "gaussian_splatting_transport/static_plugin_registry.hpp"

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "gaussian_splatting_transport/compressed_transport.hpp"
#include "gaussian_splatting_transport/raw_transport.hpp"

namespace gaussian_splatting_transport
{

namespace
{

// A function-local static, because registration happens from other
// translation units' global constructors, in an order relative to a
// namespace-scope object here that is not defined.
template<class M>
struct Registry
{
  std::mutex mutex;
  std::map<std::string, SubscriberPluginFactory<M>> subscribers;

  Registry()
  {
    subscribers[subscriberLookupName("raw")] = [] {
        return std::static_pointer_cast<SubscriberPlugin<M>>(std::make_shared<RawSubscriber<M>>());
      };
    subscribers[subscriberLookupName("compressed")] = [] {
        return std::static_pointer_cast<SubscriberPlugin<M>>(
          std::make_shared<CompressedSubscriber<M>>());
      };
  }

  static Registry & instance()
  {
    static Registry registry;
    return registry;
  }
};

}  // namespace

template<class M>
void registerStaticSubscriberPlugin(
  const std::string & lookup_name, SubscriberPluginFactory<M> factory)
{
  if (!factory) {
    return;
  }
  Registry<M> & self = Registry<M>::instance();
  std::lock_guard<std::mutex> lock(self.mutex);
  self.subscribers[lookup_name] = std::move(factory);
}

template<class M>
std::shared_ptr<SubscriberPlugin<M>> createStaticSubscriberPlugin(const std::string & lookup_name)
{
  Registry<M> & self = Registry<M>::instance();
  std::lock_guard<std::mutex> lock(self.mutex);
  const auto found = self.subscribers.find(lookup_name);
  return found == self.subscribers.end() ? nullptr : found->second();
}

template<class M>
std::vector<std::string> staticSubscriberPluginNames()
{
  Registry<M> & self = Registry<M>::instance();
  std::lock_guard<std::mutex> lock(self.mutex);
  std::vector<std::string> names;
  names.reserve(self.subscribers.size());
  for (const auto & entry : self.subscribers) {
    names.push_back(entry.first);
  }
  return names;
}

#define GAUSSIAN_SPLATTING_TRANSPORT_INSTANTIATE_REGISTRY(M) \
  template void registerStaticSubscriberPlugin<M>( \
    const std::string &, SubscriberPluginFactory<M>); \
  template std::shared_ptr<SubscriberPlugin<M>> createStaticSubscriberPlugin<M>( \
    const std::string &); \
  template std::vector<std::string> staticSubscriberPluginNames<M>();

GAUSSIAN_SPLATTING_TRANSPORT_INSTANTIATE_REGISTRY(GaussianSplats)
GAUSSIAN_SPLATTING_TRANSPORT_INSTANTIATE_REGISTRY(GaussianSplatsChunks)

}  // namespace gaussian_splatting_transport
