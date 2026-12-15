from setuptools import setup
from glob import glob
package_name = 'term_robot_control'
setup(name=package_name, version='0.1.0', packages=[package_name],
      data_files=[('share/ament_index/resource_index/packages', ['resource/'+package_name]),
                  ('share/'+package_name, ['package.xml']),
                  ('share/'+package_name+'/config', glob('config/*.yaml'))],
      install_requires=['setuptools'], zip_safe=False,
      maintainer='TermProject', maintainer_email='maintainer@example.invalid', description='SO-101 SAC adapter', license='See course source terms',
      entry_points={'console_scripts':['arm_driver = term_robot_control.arm_driver:main','policy_node = term_robot_control.policy_node:main']})
