#pragma once

#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>

// Process-start barrier only: this is not exposure synchronization.
inline void await_capture_start(const std::filesystem::path& directory,
                                const std::filesystem::path& start_file) {
    std::ofstream ready(directory / "ready");
    ready.exceptions(std::ios::failbit | std::ios::badbit);
    ready << "ready\n";
    ready.close();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!std::filesystem::exists(start_file)) {
        if (std::chrono::steady_clock::now() > deadline) {
            throw std::runtime_error("Timed out waiting for capture start barrier");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}
