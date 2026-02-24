from glob import glob
import os

from setuptools import find_packages
from setuptools import setup

package_name = 'open_manipulator_yolo_capture'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config', 'rules'), glob('config/rules/*.yaml')),
        (os.path.join('share', package_name, 'config', 'schemas'), glob('config/schemas/*.json')),
    ],
    install_requires=[
        'setuptools',
        'numpy',
        'PyYAML',
        'jsonschema',
        'onnxruntime',
        'opencv-python',
    ],
    zip_safe=True,
    maintainer='OpenManipulator Team',
    maintainer_email='team@example.com',
    description='YOLO capture worker module with JSON outputs.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'capture_worker = open_manipulator_yolo_capture.capture_worker:main',
        ],
    },
)
