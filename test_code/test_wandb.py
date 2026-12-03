import math
import random
import wandb

run = wandb.init(project="wandb-test", config={"lr": 0.001, "epochs": 10})

for epoch in range(run.config.epochs):
    loss = math.exp(-epoch / 3) + random.random() * 0.1  # fake, decreasing loss
    wandb.log({"epoch": epoch, "loss": loss})

run.finish()