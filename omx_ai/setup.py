from glob import glob
import os

from setuptools import find_packages
from setuptools import setup

package_name = 'omx_ai'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'config', 'rules'), glob('config/rules/*.yaml')),
        (os.path.join('share', package_name, 'config', 'schemas'), glob('config/schemas/*.json')),
    ],
    install_requires=[
        'setuptools',
        'PyYAML',
        'jsonschema',
        'requests',
    ],
    zip_safe=True,
    maintainer='OpenManipulator Team',
    maintainer_email='team@example.com',
    description='Natural-language text to target_pose JSON generation module.',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'omx_ai = omx_ai.omx_ai:main',
        ],
    },
)

#2026년 2월 AutoAI LAB 로봇팔 프로젝트
