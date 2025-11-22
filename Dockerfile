FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y python3-pip git && rm -rf /var/lib/apt/lists/*
RUN pip3 install --upgrade pip
# PyTorch CUDA 11.8
RUN pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu118
# Core deps
RUN pip3 install opencv-python-headless dlib face-alignment opacus scikit-learn matplotlib pandas pyyaml pillow tqdm mlflow
WORKDIR /workspace
COPY . /workspace
CMD ["bash"]
