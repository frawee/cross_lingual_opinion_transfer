from torch.utils.data import Dataset


# Define the custom dataset class

class ChatPromptDataset(Dataset):
    def __init__(self, prompts):
        self.prompts = prompts  # List of chat-format prompts

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return self.prompts[idx]
    