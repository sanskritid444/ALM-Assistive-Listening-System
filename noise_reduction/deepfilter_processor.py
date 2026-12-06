
from pathlib import Path
import soundfile as sf

from df.enhance import enhance, init_df, load_audio, save_audio


class DeepFilterProcessor:

    def __init__(self):
        print("Loading DeepFilterNet2 model...")

        self.model, self.df_state, _ = init_df(
            model_base_dir="DeepFilterNet2"
        )

        self.sample_rate = self.df_state.sr()

        print("DeepFilterNet2 loaded successfully.")
        print("Model sample rate:", self.sample_rate)

    def reduce_noise(self, input_path, output_path):

        input_path = Path(input_path)
        output_path = Path(output_path)

        if not input_path.exists():
            raise FileNotFoundError(
                f"Audio file not found: {input_path}"
            )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        audio, _ = load_audio(
            str(input_path),
            sr=self.sample_rate
        )

        enhanced_audio = enhance(
            self.model,
            self.df_state,
            audio
        )

        save_audio(
            str(output_path),
            enhanced_audio,
            self.sample_rate
        )

        original_info = sf.info(str(input_path))
        enhanced_info = sf.info(str(output_path))

        return {
            "input_file": str(input_path),
            "output_file": str(output_path),
            "original_duration": round(original_info.duration, 3),
            "enhanced_duration": round(enhanced_info.duration, 3),
            "original_sample_rate": original_info.samplerate,
            "enhanced_sample_rate": enhanced_info.samplerate,
            "model_sample_rate": self.sample_rate,
            "status": "success"
        }
