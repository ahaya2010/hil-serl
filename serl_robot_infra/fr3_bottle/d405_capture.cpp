#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <librealsense2/rs.hpp>

#include "json_output.hpp"
#include "capture_start.hpp"

namespace {
void intrinsics_json(std::ostream& out, const rs2::video_stream_profile& profile) {
    const auto value = profile.get_intrinsics();
    out << "{\"width\":" << value.width << ",\"height\":" << value.height
        << ",\"fx\":" << value.fx << ",\"fy\":" << value.fy
        << ",\"ppx\":" << value.ppx << ",\"ppy\":" << value.ppy
        << ",\"distortion_model\":" << json_string(rs2_distortion_to_string(value.model))
        << ",\"coeffs\":";
    json_array(out, value.coeffs);
    out << '}';
}

void save_frames(const std::filesystem::path& directory, const rs2::video_frame& color,
                 const rs2::depth_frame& depth) {
    // PPM is RGB; 16-bit PGM is big endian. Preserve the depth integer scale.
    std::ofstream rgb(directory / "color.ppm", std::ios::binary);
    std::ofstream z16(directory / "depth.pgm", std::ios::binary);
    rgb.exceptions(std::ios::failbit | std::ios::badbit);
    z16.exceptions(std::ios::failbit | std::ios::badbit);
    rgb << "P6\n" << color.get_width() << ' ' << color.get_height() << "\n255\n";
    const auto* color_data = static_cast<const char*>(color.get_data());
    for (int row = 0; row < color.get_height(); ++row) {
        rgb.write(color_data + row * color.get_stride_in_bytes(), color.get_width() * 3);
    }
    z16 << "P5\n" << depth.get_width() << ' ' << depth.get_height() << "\n65535\n";
    const auto* depth_data = static_cast<const std::uint8_t*>(depth.get_data());
    for (int row = 0; row < depth.get_height(); ++row) {
        const auto* pixels = reinterpret_cast<const std::uint16_t*>(
            depth_data + row * depth.get_stride_in_bytes());
        for (int column = 0; column < depth.get_width(); ++column) {
            const auto value = pixels[column];
            z16.put(static_cast<char>(value >> 8));
            z16.put(static_cast<char>(value & 0xff));
        }
    }
}
}  // namespace

int main(int argc, char* argv[]) {
    try {
        if (argc < 2 || argc > 6) {
            throw std::runtime_error("Usage: d405_capture --list | OUTPUT_DIR [SERIAL] [FRAMES] [--sequence [START_FILE]]");
        }
        const bool sequence = argc >= 5 && std::string(argv[4]) == "--sequence";
        if (argc >= 5 && !sequence) throw std::runtime_error("Unknown capture option");
        rs2::context context;
        const auto devices = context.query_devices();
        std::vector<rs2::device> cameras;
        for (const auto& device : devices) {
            if (std::string(device.get_info(RS2_CAMERA_INFO_NAME)).find("405") != std::string::npos) {
                cameras.push_back(device);
            }
        }
        if (std::string(argv[1]) == "--list") {
            std::cout << "{\"devices\":[";
            for (std::size_t index = 0; index < cameras.size(); ++index) {
                const auto& device = cameras[index];
                if (index) {
                    std::cout << ',';
                }
                std::cout << "{\"name\":" << json_string(device.get_info(RS2_CAMERA_INFO_NAME))
                          << ",\"serial\":" << json_string(device.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER))
                          << ",\"firmware\":" << json_string(device.get_info(RS2_CAMERA_INFO_FIRMWARE_VERSION))
                          << '}';
            }
            std::cout << "]}\n";
            return 0;
        }
        const std::filesystem::path directory(argv[1]);
        if (!std::filesystem::is_directory(directory) ||
            std::filesystem::exists(directory / "camera.json") ||
            std::filesystem::exists(directory / "color.ppm") ||
            std::filesystem::exists(directory / "depth.pgm")) {
            throw std::runtime_error("OUTPUT_DIR must exist and contain no previous capture");
        }
        std::string serial = argc >= 3 ? argv[2] : "";
        if (serial.empty()) {
            if (cameras.size() != 1) {
                throw std::runtime_error("Exactly one D405 or an explicit serial number is required");
            }
            serial = cameras.front().get_info(RS2_CAMERA_INFO_SERIAL_NUMBER);
        }
        const bool found = std::any_of(cameras.begin(), cameras.end(), [&](const auto& camera) {
            return serial == camera.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER);
        });
        if (!found) {
            throw std::runtime_error("Requested D405 was not found");
        }
        const int count = argc >= 4 ? std::stoi(argv[3]) : 60;
        if (count < 2 || count > 900) {
            throw std::runtime_error("FRAMES must be in [2, 900]");
        }
        rs2::pipeline pipeline(context);
        rs2::config config;
        config.enable_device(serial);
        config.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_RGB8, 15);
        config.enable_stream(RS2_STREAM_DEPTH, 640, 480, RS2_FORMAT_Z16, 15);
        const auto started = std::chrono::steady_clock::now();
        const auto profile = pipeline.start(config);
        if (argc == 6) await_capture_start(directory, argv[5]);
        if (sequence) {
            for (int warmup = 0; warmup < 3; ++warmup) pipeline.wait_for_frames(5000);
        }
        const auto device = profile.get_device();
        const float scale = device.first<rs2::depth_sensor>().get_depth_scale();
        rs2::align align(RS2_STREAM_COLOR);
        rs2::video_frame color(rs2::frame{});
        rs2::depth_frame depth(rs2::frame{});
        std::ostringstream samples;
        samples << std::setprecision(17) << '[';
        for (int index = 0; index < count; ++index) {
            const auto raw = pipeline.wait_for_frames(5000);
            const auto received = std::chrono::steady_clock::now().time_since_epoch();
            const auto raw_depth = raw.get_depth_frame();
            const auto frames = align.process(raw);
            color = frames.get_color_frame();
            depth = frames.get_depth_frame();
            if (!color || !depth || !raw_depth) {
                throw std::runtime_error("Missing RGB or depth frame");
            }
            if (index) {
                samples << ',';
            }
            const std::string frame_dir = "frame-" + std::to_string(index);
            if (sequence) {
                if (!std::filesystem::create_directory(directory / frame_dir)) {
                    throw std::runtime_error("Frame directory already exists");
                }
                save_frames(directory / frame_dir, color, depth);
            }
            samples << "{\"color_number\":" << color.get_frame_number()
                    << ",\"host_received_monotonic_ns\":"
                    << std::chrono::duration_cast<std::chrono::nanoseconds>(received).count()
                    << ",\"frame_directory\":" << (sequence ? json_string(frame_dir) : "null")
                    << ",\"depth_number\":" << raw_depth.get_frame_number()
                    << ",\"color_timestamp_ms\":" << color.get_timestamp()
                    << ",\"depth_timestamp_ms\":" << raw_depth.get_timestamp()
                    << ",\"color_clock\":" << json_string(rs2_timestamp_domain_to_string(color.get_frame_timestamp_domain()))
                    << ",\"depth_clock\":" << json_string(rs2_timestamp_domain_to_string(raw_depth.get_frame_timestamp_domain()))
                    << '}';
        }
        samples << ']';
        save_frames(directory, color, depth);
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        std::ofstream output(directory / "camera.json");
        output.exceptions(std::ios::failbit | std::ios::badbit);
        output << std::setprecision(17) << "{\"ok\":true,\"serial\":" << json_string(serial)
               << ",\"firmware\":" << json_string(device.get_info(RS2_CAMERA_INFO_FIRMWARE_VERSION))
               << ",\"sdk_version\":" << json_string(RS2_API_VERSION_STR)
               << ",\"frames\":" << count << ",\"elapsed_s\":" << elapsed
               << ",\"color_order\":\"RGB\",\"depth_aligned_to\":\"color\",\"depth_scale_m\":" << scale
               << ",\"native_color_intrinsics\":";
        const auto color_profile = profile.get_stream(RS2_STREAM_COLOR).as<rs2::video_stream_profile>();
        const auto depth_profile = profile.get_stream(RS2_STREAM_DEPTH).as<rs2::video_stream_profile>();
        intrinsics_json(output, color_profile);
        output << ",\"native_depth_intrinsics\":";
        intrinsics_json(output, depth_profile);
        output << ",\"aligned_depth_intrinsics\":";
        intrinsics_json(output, depth.get_profile().as<rs2::video_stream_profile>());
        const auto extrinsics = depth_profile.get_extrinsics_to(color_profile);
        output << ",\"depth_to_color_extrinsics\":{\"rotation_column_major\":";
        json_array(output, extrinsics.rotation);
        output << ",\"translation_m\":";
        json_array(output, extrinsics.translation);
        output << "},\"samples\":" << samples.str() << "}\n";
        pipeline.stop();
        std::cout << "Saved " << count << " RGB-D frame measurements and last aligned snapshot\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
