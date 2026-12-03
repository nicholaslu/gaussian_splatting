# Third-party notices

## point_cloud_transport

The transport framework is adapted from
[point_cloud_transport](https://github.com/ros-perception/point_cloud_transport)
4.0.7 (and its static plug-in registry, added in a fork for a statically linked
build), which is itself derived from image_transport. The adapted files keep
their copyright notices and licence at the top:

- `include/gaussian_splatting_transport/`: `exception.hpp`, `loaders.hpp`,
  `publisher.hpp`, `publisher_plugin.hpp`, `raw_transport.hpp`,
  `simple_publisher_plugin.hpp`, `simple_subscriber_plugin.hpp`,
  `static_plugin_registry.hpp`, `subscriber.hpp`, `subscriber_filter.hpp`,
  `subscriber_plugin.hpp`, `transport.hpp`;
- `src/`: `list_transports.cpp`, `manifest.cpp`, `publisher.cpp`,
  `republish.cpp`, `static_plugin_registry.cpp`, `subscriber.cpp`,
  `transport.cpp`.

The rest of the package (the compressed transport, `compression.*`,
`message_traits.hpp`, `parameters.hpp`, the Python package and its codec
module, and the tests) is this repository's own, under its Apache License 2.0.

Those files are under the BSD 3-Clause licence:

```
Copyright (c) 2023, Czech Technical University in Prague
Copyright (c) 2019, paplhjak
Copyright (c) 2009, Willow Garage, Inc.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

   * Redistributions of source code must retain the above copyright
     notice, this list of conditions and the following disclaimer.

   * Redistributions in binary form must reproduce the above copyright
     notice, this list of conditions and the following disclaimer in the
     documentation and/or other materials provided with the distribution.

   * Neither the name of the copyright holder nor the names of its
     contributors may be used to endorse or promote products derived from
     this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```
