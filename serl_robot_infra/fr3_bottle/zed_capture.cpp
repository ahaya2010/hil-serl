#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <sl/Camera.hpp>

#include "json_output.hpp"
#include "capture_start.hpp"

namespace {
// Raw RGB avoids PNG compression stalling the capture loop.
void save_rgb(const std::filesystem::path& path, sl::Mat& image) {
    std::ofstream output(path, std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output << "P6\n" << image.getWidth() << ' ' << image.getHeight() << "\n255\n";
    const auto* data = reinterpret_cast<const unsigned char*>(image.getPtr<sl::uchar4>(sl::MEM::CPU));
    std::vector<char> row(image.getWidth() * 3);
    for (size_t y = 0; y < image.getHeight(); ++y) {
        const auto* pixels = data + y * image.getStepBytes(sl::MEM::CPU);
        for (size_t x = 0; x < image.getWidth(); ++x) {
            row[3 * x] = static_cast<char>(pixels[4 * x + 2]);
            row[3 * x + 1] = static_cast<char>(pixels[4 * x + 1]);
            row[3 * x + 2] = static_cast<char>(pixels[4 * x]);
        }
        output.write(row.data(), row.size());
    }
}
}  // namespace

// Global observation only. Depth/tracking are disabled for the first acceptance
// run. Camera intrinsics do not provide a robot-base extrinsic calibration.
int main(int argc, char* argv[]) {
    try {
        if (argc < 2 || argc > 6) {
            throw std::runtime_error("Usage: zed_capture --list | OUTPUT_DIR [SERIAL] [FRAMES] [--sequence [START_FILE]]");
        }
        const bool sequence = argc >= 5 && std::string(argv[4]) == "--sequence";
        if (argc >= 5 && !sequence) throw std::runtime_error("Unknown capture option");
        const auto devices = sl::Camera::getDeviceList();
        if (std::string(argv[1]) == "--list") {
            std::cout << "{\"sdk_version\":" << json_string(sl::Camera::getSDKVersion().c_str())
                      << ",\"devices\":[";
            for (std::size_t index = 0; index < devices.size(); ++index) {
                if (index) std::cout << ',';
                const auto& device = devices[index];
                std::cout << "{\"serial\":" << device.serial_number
                          << ",\"model\":" << json_string(sl::toString(device.camera_model).c_str())
                          << ",\"state\":" << json_string(sl::toString(device.camera_state).c_str()) << '}';
            }
            std::cout << "]}\n";
            return 0;
        }
        const std::filesystem::path directory(argv[1]);
        if (!std::filesystem::is_directory(directory) ||
            std::filesystem::exists(directory / "camera.json") ||
            std::filesystem::exists(directory / "left.png") ||
            std::filesystem::exists(directory / "right.png")) {
            throw std::runtime_error("OUTPUT_DIR must exist and contain no previous capture");
        }
        const std::string serial = argc >= 3 ? argv[2] : "";
        const int count = argc >= 4 ? std::stoi(argv[3]) : 60;
        if (count < 2 || count > 900) throw std::runtime_error("FRAMES must be in [2, 900]");
        if (serial.empty() && devices.size() != 1) {
            throw std::runtime_error("Exactly one video-capable ZED or an explicit serial is required");
        }
        sl::InitParameters parameters;
        parameters.input.setFromSerialNumber(serial.empty() ? devices.front().serial_number : std::stoul(serial));
        parameters.camera_resolution = sl::RESOLUTION::HD720;
        parameters.camera_fps = 15;
        parameters.depth_mode = sl::DEPTH_MODE::NONE;
        parameters.sdk_verbose = 0;
        sl::Camera camera;
        const auto opened = camera.open(parameters);
        if (opened != sl::ERROR_CODE::SUCCESS) {
            throw std::runtime_error("ZED open failed: " + std::string(sl::toString(opened).c_str()));
        }
        const auto info = camera.getCameraInformation();
        if (argc == 6) await_capture_start(directory, argv[5]);
        if (sequence) {
            for (int warmup = 0; warmup < 3; ++warmup) {
                if (camera.grab() != sl::ERROR_CODE::SUCCESS) {
                    throw std::runtime_error("ZED warmup failed");
                }
            }
        }
        sl::Mat left, right;
        std::ostringstream samples;
        samples << '[';
        std::uint64_t previous = 0;
        const auto started = std::chrono::steady_clock::now();
        for (int index = 0; index < count; ++index) {
            const auto grabbed = camera.grab();
            const auto monotonic_received = std::chrono::steady_clock::now().time_since_epoch();
            if (grabbed != sl::ERROR_CODE::SUCCESS) {
                throw std::runtime_error("ZED grab failed: " + std::string(sl::toString(grabbed).c_str()));
            }
            const auto timestamp = camera.getTimestamp(sl::TIME_REFERENCE::IMAGE).getNanoseconds();
            if (index && timestamp <= previous) throw std::runtime_error("ZED timestamp did not increase");
            previous = timestamp;
            const auto received = std::chrono::system_clock::now().time_since_epoch();
            if (index) samples << ',';
            const std::string frame_dir = "frame-" + std::to_string(index);
            if (sequence) {
                if (!std::filesystem::create_directory(directory / frame_dir)) {
                    throw std::runtime_error("Frame directory already exists");
                }
                if (camera.retrieveImage(left, sl::VIEW::LEFT, sl::MEM::CPU) != sl::ERROR_CODE::SUCCESS ||
                    camera.retrieveImage(right, sl::VIEW::RIGHT, sl::MEM::CPU) != sl::ERROR_CODE::SUCCESS) {
                    throw std::runtime_error("ZED sequence snapshot failed");
                }
                save_rgb(directory / frame_dir / "left.ppm", left);
                save_rgb(directory / frame_dir / "right.ppm", right);
            }
            samples << "{\"image_timestamp_ns\":" << timestamp << ",\"host_received_unix_ns\":"
                    << std::chrono::duration_cast<std::chrono::nanoseconds>(received).count()
                    << ",\"host_received_monotonic_ns\":"
                    << std::chrono::duration_cast<std::chrono::nanoseconds>(monotonic_received).count()
                    << ",\"frame_directory\":" << (sequence ? json_string(frame_dir) : "null") << '}';
        }
        samples << ']';
        if (camera.retrieveImage(left, sl::VIEW::LEFT, sl::MEM::CPU) != sl::ERROR_CODE::SUCCESS ||
            camera.retrieveImage(right, sl::VIEW::RIGHT, sl::MEM::CPU) != sl::ERROR_CODE::SUCCESS ||
            left.write((directory / "left.png").string().c_str()) != sl::ERROR_CODE::SUCCESS ||
            right.write((directory / "right.png").string().c_str()) != sl::ERROR_CODE::SUCCESS) {
            throw std::runtime_error("ZED stereo snapshot failed");
        }
        std::ofstream output(directory / "camera.json");
        output.exceptions(std::ios::failbit | std::ios::badbit);
        const auto& calibration = info.camera_configuration.calibration_parameters;
        output << std::setprecision(17) << "{\"ok\":true,\"serial\":" << info.serial_number
               << ",\"sdk_version\":" << json_string(sl::Camera::getSDKVersion().c_str())
               << ",\"model\":" << json_string(sl::toString(info.camera_model).c_str())
               << ",\"frames\":" << count << ",\"width\":" << left.getWidth()
               << ",\"height\":" << left.getHeight() << ",\"fps\":15,\"depth_enabled\":false"
               << ",\"elapsed_s\":" << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count()
               << ",\"left_intrinsics\":{\"fx\":" << calibration.left_cam.fx
               << ",\"fy\":" << calibration.left_cam.fy << ",\"cx\":" << calibration.left_cam.cx
               << ",\"cy\":" << calibration.left_cam.cy << "},\"samples\":" << samples.str() << '}';
        camera.close();
        std::cout << "{\"ok\":true,\"frames\":" << count << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
