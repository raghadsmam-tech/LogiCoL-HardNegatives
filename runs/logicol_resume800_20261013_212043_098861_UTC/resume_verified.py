
import torch
import main as training

OriginalCheckpoint = training.ModelCheckpoint

class VerifiedCheckpoint(OriginalCheckpoint):
    def _save_checkpoint(self, trainer, filepath):
        super()._save_checkpoint(trainer, filepath)
        print(f"CHECKPOINT SAVED: step={trainer.global_step} | {filepath}",
              flush=True)
        if not getattr(self, "_first_save_verified", False):
            saved = torch.load(filepath, map_location="cpu", weights_only=False)
            assert saved["global_step"] == trainer.global_step
            assert saved.get("state_dict")
            assert saved.get("optimizer_states")
            assert saved.get("lr_schedulers")
            del saved
            self._first_save_verified = True
            print("FIRST NEW CHECKPOINT VERIFIED", flush=True)

training.ModelCheckpoint = VerifiedCheckpoint

if __name__ == "__main__":
    training.main(training.create_argparser())
