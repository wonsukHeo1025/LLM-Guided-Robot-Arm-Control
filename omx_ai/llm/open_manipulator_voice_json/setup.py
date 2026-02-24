from glob import glob
import os

from setuptools import find_packages
from setuptools import setup

package_name = 'open_manipulator_voice_json'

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
        'requests',
        'transformers>=4.36',  # Whisper ASR pipeline 지원
        'torch',
        'accelerate',          # Whisper 추론 속도 향상
        'sounddevice',
    ],
    zip_safe=True,
    maintainer='OpenManipulator Team',
    maintainer_email='team@example.com',
    description='Continuous voice daemon that generates target_pose JSON commands.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'voice_daemon = open_manipulator_voice_json.voice_daemon:main',
        ],
    },
)
