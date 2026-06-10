#================================================================================================================#
#   Utilities to split paired before/after image dataset into train/val/test.
#   
#   The project stores before/after images in separate folders with filenames
#   containing a shared prefix (e.g. "food_123_bef.JPG" and "food_123_aft.JPG").
#   This module finds matching pairs, splits them using stratified ratios, and
#   copies the selected files (plus optional JSON annotations) to a mirrored
#   output folder structure (`outputRoot/<split>/dataBefore` and `outputRoot/<split>/dataAfter`).
#================================================================================================================#

from sklearn.model_selection import train_test_split
import shutil
from pathlib import Path
from typing import List, Tuple
from tqdm import tqdm


class dataSplitter:
    """Find and split before/after image pairs into dataset splits.

    Args:
        datasetRoot: Root folder containing `data_before` and `data_after` subfolders.
        outputRoot: Destination root where split folders will be created.
        trainRatio: Fraction of pairs assigned to the training set.
        valRatio: Fraction assigned to validation.
        testRatio: Fraction assigned to testing.
    """

    def __init__(self, datasetRoot: str, outputRoot: str, trainRatio: float = 0.7, valRatio: float = 0.15, testRatio: float = 0.15):

        self.datasetRoot = Path(datasetRoot)
        self.outputRoot = Path(outputRoot)
        self.trainRatio = trainRatio
        self.valRatio = valRatio
        self.testRatio = testRatio

    def splitData(self):
        """Locate pairs, perform train/val/test split, and copy files.

        The function matches files by a prefix derived from the filename and the
        parent folder name. It prints progress and the number of pairs per
        split at the end.
        """

        pairs = []

        dataBefore = self.datasetRoot / 'data_before'
        dataAfter = self.datasetRoot / 'data_after'

        beforeFiles = list(dataBefore.rglob('*_bef.JPG'))
        afterFiles = list(dataAfter.rglob('*_aft.JPG'))
        print(f"Found {len(beforeFiles)} before images")
        print(f"Found {len(afterFiles)} after images")

        # Build a lookup for after-files keyed by (parent_folder, prefix).
        afterDict = {}
        for aft in afterFiles:
            foodFolder = aft.parent.name
            prefix = "_".join(aft.stem.split("_")[:2])
            afterDict[(foodFolder, prefix)] = aft

        # Iterate before-files and match to after-files using the same key.
        for b in tqdm(beforeFiles):
            foodFolder = b.parent.name
            prefix = '_'.join(b.stem.split('_')[:2])

            if (foodFolder, prefix) in afterDict:
                pairs.append((b, afterDict[(foodFolder, prefix)]))
            else:
                # Report unmatched before-images for debugging dataset issues.
                print('After files for {} is not found!'.format(b))
                continue

        # Perform two-stage splitting: train / (val+test) then split the remainder.
        trainPairs, tempPairs = train_test_split(pairs, train_size=self.trainRatio, random_state=42)
        valPairs, testPairs = train_test_split(
            tempPairs,
            train_size=self.valRatio / (self.valRatio + self.testRatio),
            random_state=42,
        )

        # Copy the resulting pairs into output folders.
        self.copySplitData("train", trainPairs)
        self.copySplitData("val", valPairs)
        self.copySplitData("test", testPairs)

        print(f"Split complete:")
        print(f"   Train: {len(trainPairs)} pairs")
        print(f"   Val:   {len(valPairs)} pairs")
        print(f"   Test:  {len(testPairs)} pairs")

    def copySplitData(self, splitName: str, pairs: List[Tuple[Path, Path]]):
        """Copy image pairs and optional JSON annotations into the split folders.

        Creates `outputRoot/<splitName>/dataBefore` and `.../dataAfter` and
        copies paired images plus any `.json` annotation files that share the
        same base name.
        """

        splitBefore = self.outputRoot / splitName / 'dataBefore'
        splitAfter = self.outputRoot / splitName / 'dataAfter'
        splitBefore.mkdir(parents=True, exist_ok=True)
        splitAfter.mkdir(parents=True, exist_ok=True)

        for beforePath, afterPath in pairs:
            baseName = "_".join(beforePath.stem.split("_")[:2])
            beforeDst = splitBefore / f"{baseName}_bef.JPG"
            afterDst = splitAfter / f"{baseName}_aft.JPG"

            shutil.copy(beforePath, beforeDst)
            shutil.copy(afterPath, afterDst)

            # Copy annotation files if present (e.g. LabelMe / VIA JSONs).
            for ext in ['.json']:
                beforeAnno = beforePath.with_suffix(ext)
                afterAnno = afterPath.with_suffix(ext)

                if beforeAnno.exists():
                    shutil.copy(beforeAnno, splitBefore / f'{baseName}_bef{ext}')
                if afterAnno.exists():
                    shutil.copy(afterAnno, splitAfter / f'{baseName}_aft{ext}')


# Simple CLI test when executed directly; adjust paths as needed.
if __name__ == "__main__":
    splitter = dataSplitter(
        datasetRoot="C:/Users/Bagas/Code/leftovers-percentage/dataset/preprocess",
        outputRoot="C:/Users/Bagas/Code/leftovers-percentage/dataset/preprocess",
    )
    splitter.splitData()
