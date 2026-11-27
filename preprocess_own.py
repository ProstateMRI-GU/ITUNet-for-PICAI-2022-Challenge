import argparse
import json
import os
from pathlib import Path
from typing import Union

import SimpleITK as sitk
from picai_prep import MHA2nnUNetConverter, atomic_image_write
from picai_prep.examples.mha2nnunet.picai_archive import \
    generate_mha2nnunet_settings
from picai_prep.preprocessing import PreprocessingSettings, Sample
from tqdm import tqdm

from classification.cls_data import make_data
from segmentation.make_dataset import make_segdata



def main(taskname="Task2201_picai_baseline"):
    """Preprocess data for (H. Kan et al.)"""
    parser = argparse.ArgumentParser()

    # input data and model directories
    parser.add_argument('--workdir', type=str, default="/workdir")
    parser.add_argument('--imagesdir', type=str, default=os.environ.get('SM_CHANNEL_IMAGES', "/input/images"))
    parser.add_argument('--labelsdir', type=str, default=os.environ.get('SM_CHANNEL_LABELS', "/input/picai_labels"))
    parser.add_argument('--outputdir', type=str, default=os.environ.get('SM_MODEL_DIR', "/output"))
    parser.add_argument("--removeslices", required=False, default=False, action="store_true",
                        help="Remove slices with many zeros in HBV image")

    args, _ = parser.parse_known_args()

    # paths
    workdir = Path(args.workdir)
    images_dir = Path(args.imagesdir)
    #labels_dir = Path(args.labelsdir)
    output_dir = Path(args.outputdir)
    splits_path = workdir / f"splits/{taskname}/splits.json"
    #annotations_dir = labels_dir / "csPCa_lesion_delineations/human_expert/resampled"

    workdir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    splits_path.parent.mkdir(parents=True, exist_ok=True)

    # descibe input data
    print(f"workdir: {workdir}")
    print(f"images_dir: {images_dir}")
    #print(f"labels_dir: {labels_dir}")
    print(f"output_dir: {output_dir}")

    print("Images folder:", os.listdir(images_dir))
    #print("Labels folder:", os.listdir(labels_dir))

    if 1==2:
        # generate conversion plans
        generate_mha2nnunet_settings(
            archive_dir=images_dir,
            annotations_dir=annotations_dir,
            output_path=splits_path,
            task=taskname,
        )

        # add preprocessing settings to conversion plan
        with open(splits_path, "r") as f:
            mha2nnunet_settings = json.load(f)
        mha2nnunet_settings["preprocessing"] = settings["preprocessing"]

        # convert data to nnU-Net Raw Data format
        archive = MHA2nnUNetConverter(
            scans_dir=images_dir,
            annotations_dir=annotations_dir,
            output_dir=output_dir / "nnUNet_raw_data",
            mha2nnunet_settings=mha2nnunet_settings,
        )
        archive.convert()

        # convert dataset without labels for semi-supervised learning
        convert_dataset_unlabeled(
            archive_dir=images_dir,
            annotations_dir=annotations_dir,
            output_dir=output_dir / "nnUNet_test_data"
        )

        # save 2D slices for classification
        make_data(
            base_dir= images_dir / "imagesTr",
            label_dir= images_dir / "labelsTr",
            d2_dir=output_dir / "classification" / "images_illness_3c",
            csv_save_path=output_dir / "classification" / "picai_illness_3c.csv",
        )

    # save 2D slices for segmentation
    make_segdata(
        base_dir= images_dir / "imagesTr",
        label_dir= images_dir / "labelsTr",
        output_dir=output_dir / "segmentation" / "segdata",
        removeslices=args.removeslices,
    )


if __name__ == '__main__':
    main()
