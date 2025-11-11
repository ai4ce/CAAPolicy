<div align="center">   

# End-to-End Visual Autonomous Parking via Control-Aided Attention
</div>

# Abstract 

Precise parking requires an end-to-end system where perception adaptively provides policy-relevant details-especially in critical areas where fine control decisions are essential. End-to-end learning offers a unified framework by directly mapping sensor inputs to control actions, but existing approaches lack effective synergy between perception and control. We find that transformer-based self-attention, when used alone, tends to produce unstable and temporally inconsistent spatial attention, which undermines the reliability of downstream policy decisions over time. Instead, we propose CAA-Policy, an end-to-end imitation learning system that allows control signal to guide the learning of visual attention via a novel Control-Aided Attention (CAA) mechanism. For the first time, we train such an attention module in a self-supervised manner, using backpropagated gradients from the control outputs instead of from the training loss. This strategy encourages the attention to focus on visual features that induce high variance in action outputs, rather than merely minimizing the training loss-a shift we demonstrate leads to a more robust and generalizable policy. To further enhance stability, CAA-Policy integrates short-horizon waypoint prediction as an auxiliary task, and introduces a separately trained motion prediction module to robustly track the target spot over time. Extensive experiments in the CARLA simulator show that \titlevariable~consistently surpasses both the end-to-end learning baseline and the modular BEV segmentation + hybrid A* pipeline, achieving superior accuracy, robustness, and interpretability. Code is released at this https URL.


[arXiv](https://arxiv.org/abs/2509.11090) 

## distribution of delta x,y,yaw, use this for tokenize
every tick(0.1s) step
![img_3.png](img_3.png)


every 10 ticks(1s) 4 step
![img_1.png](img_1.png)

waypoints
![img.png](img.png)


# News
- **[2025/11/11]** Initial code pushing.


# Setup

Clone the repo, set up CARLA 0.9.11, and build the conda environment:

```bash
git clone https://github.com/qintonguav/e2e-parking-carla.git
cd e2e-parking-carla/
conda env create -f environment.yml
conda activate E2EParking
chmod +x setup_carla.sh
./setup_carla.sh
CUDA 11.7 is used as default. We also validate the compatibility of CUDA 10.2 and 11.3.
Launch the CARLA server:

./carla/CarlaUE4.sh -opengl
...

# Evaluation (Inference with pre-trained model)
For inference, run:
python3 carla_parking_eva.py

# Acknowledgement

TODOS

Related Work in Occupancy Perception:
- [TPVFormer](https://github.com/wzzheng/TPVFormer)
- [SurroundOcc](https://github.com/weiyithu/SurroundOcc)
- [CVPR2023-3D-Occupancy-Prediction](https://github.com/CVPR2023-3D-Occupancy-Prediction/CVPR2023-3D-Occupancy-Prediction)
- [occupancy-for-nuscenes](https://github.com/FANG-MING/occupancy-for-nuscenes)
