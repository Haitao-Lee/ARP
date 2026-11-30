from torch.utils.data import DataLoader, Dataset, Subset
import numpy as np
import os
from config import args     
import SimpleITK as sitk   
from tqdm import tqdm
import data_preprocess


class dataset(Dataset):
    def __init__(self, img_list, label_list):
        self.img_list = img_list
        self.label_list = label_list
        self.xs = []
        self.ys = []

        class_samples = {0: [], 1: [], 2: []}

        for path in self.img_list:
            try:
                class_index = int(os.path.basename(path).split('_')[1][0])
                post_path = path.replace('PRE', 'POST')

                if not os.path.isfile(post_path):
                    raise FileNotFoundError(f"POST file not found for {path}")

                label2 = np.zeros(3)
                label2[class_index] = 1

                class_samples[class_index].append((path, post_path, label2))
            except (ValueError, IndexError):
                continue

        max_count = max(len(v) for v in class_samples.values() if v)

        for class_index in range(3):
            samples = class_samples[class_index]
            if not samples:
                continue

            num_to_add = max_count - len(samples)
            balanced_samples = samples[:]

            if num_to_add > 0:
                duplicates = samples * (num_to_add // len(samples)) + samples[:num_to_add % len(samples)]
                balanced_samples.extend(duplicates)

            for p, pp, l2 in balanced_samples:
                self.xs.append(p)
                self.ys.append((pp, l2))

    def __getitem__(self, index):
        path = self.xs[index]
        post_path, _y2 = self.ys[index]

        _x = sitk.GetArrayFromImage(sitk.ReadImage(path)).astype(np.float32)
        _y1 = sitk.GetArrayFromImage(sitk.ReadImage(post_path)).astype(np.float32)

        _x[_x < 0.5] = -1
        _x[_x >= 0.5] = 1
        _y1[_y1 < 0.5] = 0
        _y1[_y1 >= 0.5] = 1

        return _x, _y1, _y2
        
    def regullar_dataset(self):
        """
        Balance the dataset by duplicating samples of underrepresented classes.
        """
        # Count the number of samples for each class
        class_counts = [0, 0, 0]
        for _, label2 in self.ys:
            class_index = np.argmax(label2)  # Get the class index (0, 1, or 2)
            class_counts[class_index] += 1

        # Find the maximum count among the classes
        max_count = max(class_counts)

        # Create a new dataset with balanced classes
        balanced_xs = []
        balanced_ys = []

        for class_index in range(3):
            # Get all samples of the current class
            class_samples = [(x, y1, y2) for x, (y1, y2) in zip(self.xs, self.ys) if np.argmax(y2) == class_index]

            # Calculate how many samples need to be added to balance the class
            num_to_add = max_count - len(class_samples)

            # Duplicate samples to balance the class
            balanced_xs.extend([x for x, _, _ in class_samples])
            balanced_ys.extend([(y1, y2) for _, y1, y2 in class_samples])
            if len(class_samples) != 0:
                if num_to_add > 0:
                    duplicates = class_samples * (num_to_add // len(class_samples)) + class_samples[:num_to_add % len(class_samples)]
                    balanced_xs.extend([x for x, _, _ in duplicates])
                    balanced_ys.extend([(y1, y2) for _, y1, y2 in duplicates])

        # Update the dataset with the balanced data
        self.xs = balanced_xs
        self.ys = balanced_ys
        print(f"\nDataset balanced: class counts = {[max_count, max_count, max_count]}")
        
    
    # def __getitem__(self, idx):
    #     path = self.file_list[idx]
    #     _x = np.load(os.path.join(self.img_dir, path))["arr_0"]
    #     _y = np.load(os.path.join(self.label_dir, path))["arr_0"]
    #     _x[_x < 0.5] = -1
    #     _x[_x >= 0.5] = 1
    #     _y[_y < 0.5] = 0
    #     _y[_y >= 0.5] = 1
    #     return _x, _y
    
    def __len__(self): 
        return len(self.xs)
    
    @staticmethod
    def normalize_01(x):
        _m = x.min()
        return (x - _m) / (x.max() - _m + 1e-4)
    
    @staticmethod
    def normalize_255(x):
        return x/255    




# ---------------------------------------------------------------------------
# Train / validation / test split
#
# The reported internal evaluation set is every fifth case of
# ``internal_dir_list.txt`` (indices 0, 5, 10, ...). It must stay completely
# unseen during training, so the remaining cases are split again into a
# training set and a *disjoint* validation set used for model selection.
# The cohorts listed in ``external_dir_list.txt`` are never read here and stay
# fully held out for external validation.
# ---------------------------------------------------------------------------
TEST_STRIDE = 5

with open('internal_dir_list.txt', 'r', encoding='utf-8') as f:
    lines = [line.strip() for line in f if line.strip()]

# Reported internal test set.
test_list = lines[0::TEST_STRIDE]

# Cases available for fitting.
remaining = [line for i, line in enumerate(lines) if i % TEST_STRIDE != 0]

# Disjoint validation split carved out of the remaining cases.
validation_list = remaining[4::TEST_STRIDE]
training_list = [line for i, line in enumerate(remaining) if i % TEST_STRIDE != 4]

train_img_paths = []
train_label_paths = []
valid_img_paths = []
valid_label_paths = []

for line in training_list:
    pre_name = post_name = None
    for file_name in data_preprocess.get_file_names(line, 'nii.gz'):
        if 'PRE' in file_name:
            pre_name = file_name
            post_name = file_name.replace('PRE', 'POST')
    if pre_name is None:
        continue
    train_img_paths.append(pre_name)
    train_label_paths.append(post_name)

for line in validation_list:
    pre_name = post_name = None
    for file_name in data_preprocess.get_file_names(line, 'nii.gz'):
        if 'PRE' in file_name:
            pre_name = file_name
            post_name = file_name.replace('PRE', 'POST')
    if pre_name is None:
        continue
    valid_img_paths.append(pre_name)
    valid_label_paths.append(post_name)

print(f"[data_set] train={len(train_img_paths)}  "
      f"val={len(valid_img_paths)}  test={len(test_list)} (held out)")


train_dataset = dataset(train_img_paths, train_label_paths)
train_loader = DataLoader(dataset=train_dataset, batch_size=1, shuffle=True)
valid_dataset = dataset(valid_img_paths, valid_label_paths)
valid_loader = DataLoader(dataset=valid_dataset, batch_size=1, shuffle=True)

