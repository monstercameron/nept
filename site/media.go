package main

import (
	"bytes"
	"embed"
	"fmt"
	"image"
	"image/draw"
	"image/jpeg"
	"image/png"
	"os"
	"path/filepath"
)

//go:embed static
var static embed.FS

// photographs are the full captures, copied to media/ in the output.
//
//go:embed media/*.jpg
var photographs embed.FS

// floorCrop is the part of the 1920 by 1080 stability captures that holds the
// floor reflections.
var floorCrop = image.Rect(740, 725, 1130, 935)

// evidence returns the photographs and cuts the comparison pictures from the
// recorded results.
func evidence(root string) (map[string][]byte, error) {
	files := map[string][]byte{}
	for _, name := range []string{"fixed", "analytic", "learned", "reference"} {
		data, err := os.ReadFile(filepath.Join(root, "demo", "results", "quality", "tour", name+".png"))
		if err != nil {
			return nil, err
		}
		files["site/"+name+".png"] = data
	}
	for _, name := range []string{"initial-gpu", "initial-outages", "flashlight-outages", "ablation", "paired-fixed", "paired-analytic"} {
		data, err := os.ReadFile(filepath.Join(root, "demo", "results", "quality", "tour", name+".json"))
		if err != nil {
			return nil, err
		}
		files["research/data/"+name+".json"] = data
	}
	for out, name := range map[string]string{"classic.png": "pt_2048.png", "cached.png": "nept_144.png"} {
		data, err := os.ReadFile(filepath.Join(root, "research", "runs", "2026-12-25-003", "resolution", "results", name))
		if err != nil {
			return nil, err
		}
		files["site/"+out] = data
	}
	for _, name := range []string{"range.jpg", "dark.jpg", "cloth.jpg"} {
		data, err := photographs.ReadFile("media/" + name)
		if err != nil {
			return nil, err
		}
		files["media/"+name] = data
	}
	for _, p := range []struct {
		name, src string
		crop      image.Rectangle
	}{
		{"site/bottle.jpg", "quality/lighting/bench.png", image.Rectangle{}},
		{"site/cleared.jpg", "quality/lighting/cleared.png", image.Rectangle{}},
		{"site/floor-before.png", "stability/before.png", floorCrop},
		{"site/floor-after.png", "stability/after.png", floorCrop},
	} {
		img, err := readPNG(filepath.Join(root, "demo", "results", filepath.FromSlash(p.src)))
		if err != nil {
			return nil, err
		}
		var buf bytes.Buffer
		if p.crop.Empty() {
			err = jpeg.Encode(&buf, img, &jpeg.Options{Quality: 92})
		} else {
			// The crops stay lossless: their grain is the subject.
			if !p.crop.In(img.Bounds()) {
				return nil, fmt.Errorf("%s is smaller than its crop", p.src)
			}
			cut := image.NewNRGBA(image.Rect(0, 0, p.crop.Dx(), p.crop.Dy()))
			draw.Draw(cut, cut.Bounds(), img, p.crop.Min, draw.Src)
			err = png.Encode(&buf, cut)
		}
		if err != nil {
			return nil, err
		}
		files[p.name] = buf.Bytes()
	}
	return files, nil
}

func readPNG(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return img, nil
}
