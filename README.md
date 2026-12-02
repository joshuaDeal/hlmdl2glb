# hlmdl2glb.py
Python script for converting [`.mdl` assets from GoldSrc games](https://developer.valvesoftware.com/wiki/MDL_(GoldSrc)) to [`.glb`](https://en.wikipedia.org/wiki/GlTF).

I cooked this up with GLM-5.3-Flash and figured I'd share it in case anyone else out there finds themselves needing such a thing.

I've tested it with assets from Half-Life and Team Fortress Classic, but it should work with all v10 Half-Life MDL files.

## Usage

```
usage: hlmdl2glb.py [-h] [--no-anim] [--skin SKIN] [--variant VARIANT] [--uv-engine] [-v] input [output]

Convert a GoldSrc (Half-Life) .MDL model to .glb

positional arguments:
  input              input .mdl file
  output             output .glb file or directory (default: <input name>.glb in the current directory)

options:
  -h, --help         show this help message and exit
  --no-anim          skip animation sequences
  --skin SKIN        skin family index (default 0)
  --variant VARIANT  bodygroup variant index for every bodypart (default 0)
  --uv-engine        use s/w UV mapping instead of s/(w-1)
  -v, --verbose
```

### Example Usage

```
hlmdl2glb.py model.mdl
```
Uses `model.mdl` to create `model.glb`.

You can set a specific output file.
```
hlmdl2glb.py model.mdl filename.glb
```
