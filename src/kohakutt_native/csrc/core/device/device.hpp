// Device-side profile populated before the stream starts on each mesh open.
#pragma once

#include <tt-metalium/mesh_device.hpp>

#include "core/device/tt_bridge.hpp"

namespace ktt::bridge::detail {

    struct DeviceProfile : DeviceProfileInfo {
        tt::ARCH arch;
        bool split_mcast_y;
    };

    const DeviceProfile& device_profile();
    bool is_wormhole();
    bool is_blackhole();

}  // namespace ktt::bridge::detail
