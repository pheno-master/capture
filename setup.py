from glob import glob

from setuptools import find_packages, setup

package_name = "capture"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Erlend Rømo",
    description="Image and pose acquisition for arm-based 3D plant reconstruction.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "scan = capture.ros.scan_node:main",
            "export_colmap = capture.tools.export_colmap:main",
            "check_motion = capture.tools.check_motion:main",
            "read_arm = capture.tools.read_arm:main",
        ],
    },
)
