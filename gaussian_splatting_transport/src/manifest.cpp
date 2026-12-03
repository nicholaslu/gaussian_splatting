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
// Adapted from point_cloud_transport's src/manifest.cpp.
//
// The plug-ins are compiled into gaussian_splatting_transport itself, which
// also seeds the static registry with the subscribers; this library only
// declares them to pluginlib.

#include "pluginlib/class_list_macros.hpp"

#include "gaussian_splatting_transport/compressed_transport.hpp"
#include "gaussian_splatting_transport/raw_transport.hpp"

PLUGINLIB_EXPORT_CLASS(
  gaussian_splatting_transport::SplatsRawPublisher,
  gaussian_splatting_transport::SplatsPublisherPlugin)
PLUGINLIB_EXPORT_CLASS(
  gaussian_splatting_transport::SplatsRawSubscriber,
  gaussian_splatting_transport::SplatsSubscriberPlugin)
PLUGINLIB_EXPORT_CLASS(
  gaussian_splatting_transport::SplatsCompressedPublisher,
  gaussian_splatting_transport::SplatsPublisherPlugin)
PLUGINLIB_EXPORT_CLASS(
  gaussian_splatting_transport::SplatsCompressedSubscriber,
  gaussian_splatting_transport::SplatsSubscriberPlugin)

PLUGINLIB_EXPORT_CLASS(
  gaussian_splatting_transport::ChunksRawPublisher,
  gaussian_splatting_transport::ChunksPublisherPlugin)
PLUGINLIB_EXPORT_CLASS(
  gaussian_splatting_transport::ChunksRawSubscriber,
  gaussian_splatting_transport::ChunksSubscriberPlugin)
PLUGINLIB_EXPORT_CLASS(
  gaussian_splatting_transport::ChunksCompressedPublisher,
  gaussian_splatting_transport::ChunksPublisherPlugin)
PLUGINLIB_EXPORT_CLASS(
  gaussian_splatting_transport::ChunksCompressedSubscriber,
  gaussian_splatting_transport::ChunksSubscriberPlugin)
