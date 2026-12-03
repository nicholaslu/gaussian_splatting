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
// Adapted from point_cloud_transport/loader_fwds.hpp, templated on the
// message type.

#pragma once

#include <memory>

#include "pluginlib/class_loader.hpp"

#include "gaussian_splatting_transport/message_traits.hpp"
#include "gaussian_splatting_transport/publisher_plugin.hpp"
#include "gaussian_splatting_transport/subscriber_plugin.hpp"

namespace gaussian_splatting_transport
{

template<class M>
using PublisherLoader = pluginlib::ClassLoader<PublisherPlugin<M>>;
template<class M>
using PublisherLoaderPtr = std::shared_ptr<PublisherLoader<M>>;
template<class M>
using SubscriberLoader = pluginlib::ClassLoader<SubscriberPlugin<M>>;
template<class M>
using SubscriberLoaderPtr = std::shared_ptr<SubscriberLoader<M>>;

// Plug-ins a loader creates must not outlive it: the loader unloads their
// library when it goes. Publisher and Subscriber keep theirs for that reason.
template<class M>
PublisherLoaderPtr<M> makePublisherLoader()
{
  return std::make_shared<PublisherLoader<M>>(kPackageName, MessageTraits<M>::publisher_base);
}

template<class M>
SubscriberLoaderPtr<M> makeSubscriberLoader()
{
  return std::make_shared<SubscriberLoader<M>>(kPackageName, MessageTraits<M>::subscriber_base);
}

}  // namespace gaussian_splatting_transport
