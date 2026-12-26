// Command site generates the static NePT publication.
//
//	cd site && go run . -out ../dist
//
// It writes index.html, research/index.html, thesis/index.html, site/ and media/ into the output
// directory. Every link is relative, so the result works at any subpath. Nothing
// else there is touched. The WebGPU demo belongs in demo/.
package main

import (
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
)

func main() {
	out := flag.String("out", "../dist", "directory to write the site into")
	root := flag.String("root", "..", "repository root, for the shipped models and recorded results")
	flag.Parse()
	if err := build(*root, *out, researchArticle()); err != nil {
		log.Fatal("site: ", err)
	}
	fmt.Println("site: wrote", *out)
}

// build renders the pages and writes them with their assets.
func build(root, out, article string) error {
	networks, err := loadNetworks(root)
	if err != nil {
		return err
	}
	files, err := evidence(root)
	if err != nil {
		return err
	}
	for name, asset := range map[string]string{
		"archivo.woff2": "static/archivo.woff2", "ARCHIVO-OFL.txt": "static/ARCHIVO-OFL.txt", "site.js": "static/site.js", "predict.js": "static/predict.js",
	} {
		data, err := static.ReadFile(asset)
		if err != nil {
			return err
		}
		files["site/"+name] = data
	}
	files["research/references.bib"] = bibtex()
	doc, err := loadThesis(root, files)
	if err != nil {
		return err
	}
	pages, err := render(networks, article, doc)
	if err != nil {
		return err
	}
	for name, data := range pages {
		files[name] = data
	}
	for name, data := range files {
		path := filepath.Join(out, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(path, data, 0o644); err != nil {
			return err
		}
	}
	return nil
}
