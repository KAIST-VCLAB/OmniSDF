# OmniSDF: Scene Reconstruction using Omnidirectional Signed Distance Functions and Adaptive Binoctrees
---
### [Project Page](https://vclab.kaist.ac.kr/cvpr2024p2/index.html) | [Paper](https://vclab.kaist.ac.kr/cvpr2024p2/OmniSDF.pdf) | [Dataset]()


[Hakyeong Kim](https://sites.google.com/view/hakyeongkim),
[Andréas Meuleman](https://ameuleman.github.io/),
[Hyeonjoong Jang](http://vclab.kaist.ac.kr/hjjang/),
[James Tompkin](https://jamestompkin.com/),
[Min H. Kim](http://vclab.kaist.ac.kr/minhkim/)

This repository is the official implementation of the paper **OmniSDF: Scene Reconstruction using Omnidirectional Signed Distance Functions and Adaptive Binoctrees** presented in CVPR 2024.

![teaser](assets/teaser.png)

## Tested Environments
> * OS  : Ubuntu 20.04.5 LTS   
> * CPU : Intel(R) Xeon(R) Silver 4214R CPU @ 2.40GHz
> * GPU : NVIDIA RTX A6000
> * CUDA toolkit ver. >=12.0

## Dataset convention
We provide a synthetic [dataset](https://drive.google.com/file/d/1YChMCvrgfMxODpWl7qGukXzu58rr4B6x/view?usp=drive_link) for the demo.
Input data are organized as follows:
```
input_video
|--<scene_name>
   |-- idepth              # Inverse depth extracted from pretrained network
       |-- 0.exr
       |-- 1.exr
       ...
   |-- traj.csv            # Camera-to-world matrix
   |-- video.mp4           # Egocentric RGB video
   |-- mask_img.png        # Mask image to mask out camera stick

```
Download and unzip files in ```./dataset``` before running the demo.

## Installation

Set up the environment by building docker image

```
cd env
docker build --build-arg PHYSICAL_UID=$(id -u) --build-arg PHYSICAL_GID=$(id -g) -t omnisdf:1.0 .
cd ../
```

Run docker container

```
docker run -d --gpus '"device=0"' -w /code/src/ \
-v $(pwd)/dataset:/data \
-v $(pwd):/code/src \
--name omnisdf \
-it omnisdf:1.0
```

Start interacting with the running container

```
docker exec -it omnisdf /bin/bash
```

Build custom CUDA library for binoctree by running the code below inside the docker container.

```
cd binoctree/clib
python3 setup.py clean --all install
cd ../../
```
 

## Demo

To train SDF network, run below:
```
python3 main.py --mode=train --conf="./confs/sponza_demo.conf"
```
To extract mesh from trained network, run below:
```
python3 main.py --mode=validate_mesh --conf="./confs/sponza_demo.conf" --is_continue
```
* Note: Set configuration `general.debug` to False to save memory space. Running as debug mode will save point clouds of binoctree vertices during the training.

## Trained model
We provide our trained model of the Sponza scene.   
To extract mesh from trained network, run below:
```
python3 main.py --mode=validate_mesh --conf="./confs/sponza_release.conf" --is_continue
```


## Acknowledgement
Our code is built upon [NeuS](https://github.com/Totoro97/NeuS).
Thanks for this great project.

## BibTeX
Please cite as:
```
@InProceedings{Kim_2024_CVPR,
   author = {Hakyeong Kim and Andreas Meuleman and Hyeonjoong Jang and 
   James Tompkin and Min H. Kim},
   title = {OmniSDF: Scene Reconstruction using
   Omnidirectional Signed Distance Functions and Adaptive Binoctrees},
   booktitle = {IEEE Conference on Computer Vision and 
      Pattern Recognition (CVPR)},
   month = {June},
   year = {2024}
}
```
