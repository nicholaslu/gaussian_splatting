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
// Adapted from point_cloud_transport/static_plugin_registry.hpp (the static
// registry added to the point_cloud_transport fork for the iPadOS build),
// templated on the message type.

#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "gaussian_splatting_transport/message_traits.hpp"
#include "gaussian_splatting_transport/subscriber_plugin.hpp"

namespace gaussian_splatting_transport
{

// pluginlib finds a transport by opening a library at run time, which a
// statically linked application has no way to do. Subscriber asks this
// registry before the class loader. It starts out holding this package's raw
// and compressed subscribers, which are part of the library rather than
// loaded into it, so a static build needs no registration for those; an
// application linking other transports registers them here.
template<class M>
using SubscriberPluginFactory = std::function<std::shared_ptr<SubscriberPlugin<M>>()>;

template<class M>
void registerStaticSubscriberPlugin(
  const std::string & lookup_name, SubscriberPluginFactory<M> factory);

// Null when nothing is registered under lookup_name.
template<class M>
std::shared_ptr<SubscriberPlugin<M>> createStaticSubscriberPlugin(const std::string & lookup_name);

template<class M>
std::vector<std::string> staticSubscriberPluginNames();

#define GAUSSIAN_SPLATTING_TRANSPORT_DECLARE_REGISTRY(M) \
  extern template void registerStaticSubscriberPlugin<M>( \
    const std::string &, SubscriberPluginFactory<M>); \
  extern template std::shared_ptr<SubscriberPlugin<M>> createStaticSubscriberPlugin<M>( \
    const std::string &); \
  extern template std::vector<std::string> staticSubscriberPluginNames<M>();

GAUSSIAN_SPLATTING_TRANSPORT_DECLARE_REGISTRY(GaussianSplats)
GAUSSIAN_SPLATTING_TRANSPORT_DECLARE_REGISTRY(GaussianSplatsChunks)

#undef GAUSSIAN_SPLATTING_TRANSPORT_DECLARE_REGISTRY

}  // namespace gaussian_splatting_transport
