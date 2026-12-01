import os
import torch
import numpy as np
import random
import wandb
from tqdm import tqdm
from torchvision import transforms
from torch.utils.data import DataLoader, Subset

from moviad.models.filo.filo import FiLoModel, FiLoArgs
from moviad.models.training_args import TrainingArgs
from moviad.trainers.trainer import Trainer
from moviad.trainers.trainer_filo import FiLoTrainer
from moviad.datasets.cps_ad2d.cpsad2d_dataset import CPSAD2DDataset
from moviad.datasets.dataset_arguments import DatasetArguments
from moviad.utilities.evaluation.metrics import MetricLvl, RocAuc, AvgPrec, F1, ProAuc
from moviad.utilities.evaluation.evaluator import Evaluator


OPENAI_DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_DATASET_STD = (0.26862954, 0.26130258, 0.27577711)

def test_filo_model():
    
    device = torch.device("cuda:2" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")
    print(f"Using device: {device}")

    img_size = 224

    transform_list = [
        transforms.ToTensor(),
        transforms.Resize((img_size, img_size)),
        transforms.Normalize(mean=OPENAI_DATASET_MEAN, std=OPENAI_DATASET_STD)
    ]

    wandb.init(project="filo_test", entity="test_cpsad2d", name="miic_wafer_2", mode="disabled")


    path_cps = "/home/nicola_berti/example_proj/CPS-AD2D"
    dataset_cps_name = "cps" 

    args = DatasetArguments(
        dataset_path=path_cps,
        img_size=(img_size, img_size),
        gt_mask_size=(img_size, img_size),
        image_transform_list=transform_list
    )

    train_dataset = CPSAD2DDataset(args, split="train")
    train_dataset = Subset(train_dataset, list(range(0, 3)))
    test_dataset = CPSAD2DDataset(args, split="test")
    test_dataset = Subset(test_dataset, list(range(0, 3)))


    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Test dataset size: {len(test_dataset)}")

    model = FiLoModel(
        device=device,
        image_size=img_size,
        feature_list=[6, 12, 18, 24],
        box_threshold=0.25,
        text_threshold=0.25,
        area_threshold=0.7,
        n_ctx=12,
        dataset_name="cps",  
        dino_checkpoint_path="mvtec",          
        filo_checkpoint_path= "/home/nicola_berti/example_proj/test_filo.pth",
        category="ceramic package substrate"           
    )
    model.to(device)

    training_args = FiLoArgs(
        epochs = 1,
        evaluation_epoch_interval = 1,
        train_adapter = True,
        adapter_epochs = 1,
        batch_size = 1
    )
    training_args.init_train(model)
    print(f"Verifica finale - train_adapter è: {training_args.train_adapter}")

    print("\n--- Inizio Training  ---")
    
    trainer = FiLoTrainer(
        training_args,
        model,
        test_dataset,
        test_dataset,
        metrics=[
            RocAuc(MetricLvl.IMAGE),
            RocAuc(MetricLvl.PIXEL),
            AvgPrec(MetricLvl.IMAGE),
            AvgPrec(MetricLvl.PIXEL),
            F1(MetricLvl.IMAGE),
            F1(MetricLvl.PIXEL),
            ProAuc(MetricLvl.PIXEL),
        ],
        device=device,
        logger=wandb,
        save_path= "/home/nicola_berti/example_proj/test_filo.pth",
        saving_criteria=None,
    )

    trainer.train()
        

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == '__main__':
    setup_seed(42)
    test_filo_model()