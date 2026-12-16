// swift-tools-version: 5.12
// Copyright (c) 2026 Igor M. Zhuk (Nondual-Observer).
// Licensed under the Cuckoo Non-Commercial Research License v1.0 (see ../LICENSE).
// No patent license is granted for commercial use.

import PackageDescription

let package = Package(
    name: "Cuckoo4BMetal",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "Cuckoo4BMetal",
            targets: ["Cuckoo4BMetal"]
        ),
        .executable(
            name: "cuckoo-metal",
            targets: ["CuckooMetalCLI"]
        ),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.31.4"),
    ],
    targets: [
        .target(
            name: "Cuckoo4BMetal",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ],
            path: "Sources/Cuckoo4BMetal"
        ),
        .executableTarget(
            name: "CuckooMetalCLI",
            dependencies: ["Cuckoo4BMetal"],
            path: "Sources/CuckooMetalCLI"
        ),
        .testTarget(
            name: "Cuckoo4BMetalTests",
            dependencies: ["Cuckoo4BMetal"],
            path: "Tests/Cuckoo4BMetalTests"
        ),
    ]
)
