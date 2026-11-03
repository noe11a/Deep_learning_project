# Deep_learning_project
Image Generation with a Diffusion Model
Project overview
This project is part of a Deep Learning course. The goal is to train a diffusion model to generate new images from random Gaussian noise.

We start with FashionMNIST and follow ideas from the paper Elucidating the Design Space of Diffusion-Based Generative Models (Karras et al., 2022).

The project has three main parts: training a denoising network, generating images with Euler sampling, and improving the model using noise conditioning.
Weekly checkpoints
Week 1 — Data and preparation
- [ ] Read the notebook instructions and the main ideas of the paper.
- [ ] Load FashionMNIST using data.py.
- [ ] Visualize clean and noisy images.
- [ ] Implement c_in, c_out, c_skip, and c_noise.
- [ ] Check tensor shapes and broadcasting.
Checkpoint: Data loading and noise generation work.
Week 2 — Training
- [ ] Start with the model in model.py.
- [ ] Implement the EDM training target and MSE loss.
- [ ] Train the network F_theta.
- [ ] Plot the training loss.
- [ ] Save a model checkpoint.
Checkpoint: The training runs and the loss decreases.
Week 3 — Image generation
- [ ] Build the full denoiser D_theta from the trained network.
- [ ] Create a decreasing noise schedule with build_sigma_schedule.
- [ ] Implement Euler sampling.
- [ ] Generate FashionMNIST-like images from Gaussian noise.
- [ ] Visualize intermediate denoising steps.
Checkpoint: The model generates first images, even if their quality is low.
Week 4 — Improve the model
- [ ] Connect NoiseEmbedding to the network.
- [ ] Try conditional BatchNorm2d for noise conditioning.
- [ ] Retrain the improved model.
- [ ] Optionally try zero initialization for selected convolution layers.
- [ ] Compare generated images with the baseline model.
Checkpoint: A noise-conditioned model is trained and compared with the baseline.
Week 5 — Evaluation and final version
- [ ] Evaluate both models using FID under the same evaluation setup.
- [ ] Compare the results and discuss limitations.
- [ ] Save examples of generated images.
- [ ] Clean up the code and notebook outputs.
- [ ] Update the README and push the final version to GitHub.
Checkpoint: The project is documented, evaluated, and reproducible.
Main method
During training, we add Gaussian noise to a clean image:

x = y + sigma * epsilon

We train a neural network F_theta using the EDM denoising parameterization. During generation, we start from random noise and progressively denoise it using a decreasing noise schedule and Euler's method.
Project files
The initial project includes instructions.ipynb, data.py, and model.py. Additional files can be organized as follows (adapt this list to the actual repository):
.
├── README.md
├── instructions.ipynb
├── data.py
├── model.py
├── train.py                 # To create
├── sample.py                # To create
├── results/                 # Selected figures and results
└── .gitignore
Running the project
1. Install Python, PyTorch, torchvision, matplotlib, and Jupyter.
2. Open instructions.ipynb and follow the provided steps.
3. Train the model and save its weights locally.
4. Run the sampling code to generate images.
5. Compare the baseline and improved models.
Exact commands and settings will be added when the training and sampling scripts are complete.
Optional extensions
- Class-conditioned image generation.
- Classifier-free guidance.
- A different dataset, such as CelebA.
- Architecture and sampling improvements.
Reference
Karras, T., Aittala, M., Aila, T., & Laine, S. (2022). Elucidating the Design Space of Diffusion-Based Generative Models. NeurIPS.

Paper: https://openreview.net/pdf?id=k7FuTOWMOc7
