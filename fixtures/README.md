# DorShav image fixtures

The 58 files in [sources](sources/) are test inputs. The five files below are the authoritative visual references. Preserve the original bytes and filenames. All five also occur in the input batch. The 63 paths represent 30 distinct files by content.

| Dashboard | Reference |
| --- | --- |
| Student | [21320(7).webp](<source-of-truth/21320(7).webp>) |
| Teacher | [21325(7).webp](<source-of-truth/21325(7).webp>) |
| Rabbi | [21326(1).webp](<source-of-truth/21326(1).webp>) |
| Staff | [21327(1).webp](<source-of-truth/21327(1).webp>) |
| Student (identical copy) | [21328(20261220-065209).webp](<source-of-truth/21328(20261220-065209).webp>) |

The uploaded references were labelled PNG but arrived as WebP. Both Student files are identical. No conversion was applied to the stored files.

From the repository root, run `sha256sum -c fixtures/SHA256SUMS` and `python check_images.py fixtures` with Pillow installed. These checks cover file integrity and lossless PNG re-encoding of decoded RGBA pixels. They do not measure similarity between a rendered UI and a reference.
