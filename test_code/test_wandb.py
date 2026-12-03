import os # for testing purposes :(

from dotenv import load_dotenv, find_dotenv
load_dotenv()

import math
import random
import wandb

print("env file:", find_dotenv(usecwd=True))
load_dotenv(find_dotenv(usecwd=True), override=True)
print("key starts with:", os.environ.get("WANDB_API_KEY", "NOT SET")[:6])

run = wandb.init(project="wandb-test", config={"lr": 0.001, "epochs": 10})

for epoch in range(run.config.epochs):
    loss = math.exp(-epoch / 3) + random.random() * 0.1  # fake, decreasing loss
    wandb.log({"epoch": epoch, "loss": loss})

run.finish()