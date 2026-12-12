"""Import smoke tests with the pinned dependencies. No checkpoint or GPU is required."""
import unittest


class OptionalImportTests(unittest.TestCase):
    def test_xti_training_parser(self):
        import train_textual_inversion_XTI as xti

        self.assertIn("--token_string", xti.setup_parser()._option_string_actions)

    def test_slicing_vae(self):
        from library import slicing_vae

        self.assertTrue(callable(slicing_vae.get_down_block))
        self.assertTrue(callable(slicing_vae.get_up_block))

    def test_tiny_cpu_slicing_encoder_decoder_without_xformers(self):
        from unittest.mock import patch
        import torch
        from library.slicing_vae import SlicingAutoencoderKL
        with patch.object(torch.cuda, "is_available", return_value=False), torch.no_grad():
            vae = SlicingAutoencoderKL(block_out_channels=(8, 8), norm_num_groups=4, num_slices=2,
                                      down_block_types=("DownEncoderBlock2D",) * 2,
                                      up_block_types=("UpDecoderBlock2D",) * 2)
            x = torch.zeros((1, 3, 16, 16), device="cpu")
            z = vae.encode(x).latent_dist.mode()
            self.assertEqual(z.shape, (1, 4, 8, 8))
            decoded = vae.decode(z).sample
            self.assertEqual(decoded.shape, x.shape)
            self.assertTrue(torch.isfinite(decoded).all())
