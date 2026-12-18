## ENM5310 Final Project: Gait Emergence in Reinforcement Learning

This is my final project for ENM 5310. 

# Abstract:
Reinforcement learning, while able to generate rich locomotion behaviors in legged robots, is often hypersensitive to reward structures, causing unintended behaviors and a loss of generalization. One such example of this is energy efficient locomotion in legged systems, where different gait patterns are locally optimal at different locomotion speeds, and natural gait transitions to consume the least amount of energy. However depending on the reward structure, legged systems trained with reinforcement learning may not follow the same gaits and transitions. In this project, we set out to examine reward structures in reinforcement learning on a 2D bipedal robot in order to achieve energy efficient locomotion. Proximal Policy Optimization is utilized to train the robot based on various reward formulations, resulting in varying locomotion strategies (or lack thereof). By testing over a variety of reward types and weightings, we can better understand the usefulness of different rewards for overcoming various local minima.

# File Descriptions:
- **env.py:** the environment class for running basic functions with the walker2D in MuJoCo
- **ppo.ipynb:** contains the implementation of PPO, associated reward function, training code and visualizations.
- **ppo_params_gallop2.msgpack** saved weights for galloping
- **galloping.zip** a compressed mp4 of the biped galloping
- **ENM5310_Report** my final report
  
