import os
import random
import shutil


# Dataset folder
target_folder = "./traces_INS"
# The percentage of files to use as test data
frac = 0.1


def split_test(folder_path: str, fraction: float = 0.1) -> None:
    """
    Randomly move a fraction of files from folder_path into a 'test' subfolder.

    If the test subfolder already exists, all files inside it are moved back
    to the parent folder before a new random selection is made.

    Args:
        folder_path: Path to the folder containing the files.
        fraction:    Fraction of files to move (default 0.1 = 10%).
    """
    folder_path = os.path.abspath(folder_path)
    test_dir = os.path.join(folder_path, "test")

    if not os.path.isdir(folder_path):
        raise ValueError(f"Folder not found: {folder_path}")

    if not os.path.isdir(test_dir):
        os.makedirs(test_dir)
        print(f"Created test folder: {test_dir}")
    else:
        existing = [f for f in os.listdir(test_dir)
                    if os.path.isfile(os.path.join(test_dir, f))]
        if existing:
            print(f"Found existing test folder with {len(existing)} file(s). "
                  "Moving them back before resampling...")
            for filename in existing:
                src = os.path.join(test_dir, filename)
                dst = os.path.join(folder_path, filename)
                shutil.move(src, dst)

    all_files = [
        f for f in os.listdir(folder_path)
        if os.path.isfile(os.path.join(folder_path, f))
    ]

    if not all_files:
        print("No files found in the folder. Nothing to do.")
        return

    n_test = max(1, round(len(all_files) * fraction))
    selected = random.sample(all_files, n_test)

    for filename in selected:
        src = os.path.join(folder_path, filename)
        dst = os.path.join(test_dir, filename)
        shutil.move(src, dst)

    print(f"Done! Moved {n_test}/{len(all_files)} files "
          f"({fraction * 100:.0f}%) to '{test_dir}'.")


if __name__ == "__main__":
    split_test(target_folder, frac)