package main

import (
	"fmt"
	"html"
	"strings"
)

// The rendered bibliography and the downloadable records share one source.
type paper struct {
	key, authors, title, venue, year, volume, issue, pages, doi, url string
}

var works = []paper{
	{"kajiya", "James T. Kajiya", "The Rendering Equation", "SIGGRAPH", "1986", "", "", "143--150", "10.1145/15922.15902", ""},
	{"goral", "Cindy M. Goral and Kenneth E. Torrance and Donald P. Greenberg and Bennett Battaile", "Modeling the Interaction of Light Between Diffuse Surfaces", "SIGGRAPH", "1984", "", "", "213--222", "10.1145/800031.808601", ""},
	{"nedo", "Jingyu Zhou and Chenyang Zhou and Junjie Cao and Miles Macklin and Anka He Chen", "Neural Deformable Optimizer", "arXiv:2612.31513v2", "2026", "", "", "", "10.48550/arXiv.2612.31513", "https://arxiv.org/abs/2612.31513v2"},
	{"anderson", "Homer F. Walker and Peng Ni", "Anderson Acceleration for Fixed-Point Iterations", "SIAM Journal on Numerical Analysis", "2011", "49", "4", "1715--1735", "10.1137/10078356X", ""},
	{"nis", "Thomas Müller and Brian McWilliams and Fabrice Rousselle and Markus Gross and Jan Novák", "Neural Importance Sampling", "ACM Transactions on Graphics", "2019", "38", "5", "", "10.1145/3341156", ""},
	{"radiosity", "Saeed Hadadan and Shuhong Chen and Matthias Zwicker", "Neural Radiosity", "ACM Transactions on Graphics", "2021", "40", "6", "", "10.1145/3478513.3480569", ""},
	{"svgf", "Christoph Schied and Anton S. Kaplanyan and Chris Wyman and Anjul Patney and Chakravarty R. Alla Chaitanya and John Burgess and Shiqiu Liu and Carsten Dachsbacher and Aaron Lefohn and Marco Salvi", "Spatiotemporal Variance-Guided Filtering: Real-Time Reconstruction for Path-Traced Global Illumination", "High Performance Graphics", "2017", "", "", "1--12", "10.1145/3105762.3105770", ""},
	{"taa", "Lei Yang and Shiqiu Liu and Marco Salvi", "A Survey of Temporal Antialiasing Techniques", "Computer Graphics Forum", "2020", "39", "2", "607--621", "10.1111/cgf.14018", ""},
	{"irradiance", "Gregory J. Ward and Francis M. Rubinstein and Robert D. Clear", "A Ray Tracing Solution for Diffuse Interreflection", "ACM SIGGRAPH Computer Graphics", "1988", "22", "4", "85--92", "10.1145/378456.378490", ""},
	{"nrc", "Thomas Müller and Fabrice Rousselle and Jan Novák and Alexander Keller", "Real-Time Neural Radiance Caching for Path Tracing", "ACM Transactions on Graphics", "2021", "40", "4", "", "10.1145/3450626.3459812", ""},
	{"guiding", "Thomas Müller and Markus Gross and Jan Novák", "Practical Path Guiding for Efficient Light-Transport Simulation", "Computer Graphics Forum", "2017", "36", "4", "91--100", "10.1111/cgf.13227", ""},
	{"restir", "Benedikt Bitterli and Chris Wyman and Matt Pharr and Peter Shirley and Aaron Lefohn and Wojciech Jarosz", "Spatiotemporal Reservoir Resampling for Real-Time Ray Tracing with Dynamic Direct Lighting", "ACM Transactions on Graphics", "2020", "39", "4", "", "10.1145/3386569.3392481", ""},
	{"adaptive", "Alexandr Kuznetsov and Nima Khademi Kalantari and Ravi Ramamoorthi", "Deep Adaptive Sampling for Low Sample Count Rendering", "Computer Graphics Forum", "2018", "37", "4", "35--44", "10.1111/cgf.13473", ""},
	{"kernel", "Steve Bako and Thijs Vogels and Brian McWilliams and Mark Meyer and Jan Novák and Alex Harvill and Pradeep Sen and Tony DeRose and Fabrice Rousselle", "Kernel-Predicting Convolutional Networks for Denoising Monte Carlo Renderings", "ACM Transactions on Graphics", "2017", "36", "4", "", "10.1145/3072959.3073708", ""},
	{"recurrent", "Chakravarty R. Alla Chaitanya and Anton S. Kaplanyan and Christoph Schied and Marco Salvi and Aaron Lefohn and Derek Nowrouzezahrai and Timo Aila", "Interactive Reconstruction of Monte Carlo Image Sequences Using a Recurrent Denoising Autoencoder", "ACM Transactions on Graphics", "2017", "36", "4", "", "10.1145/3072959.3073601", ""},
	{"ddgi", "Zander Majercik and Jean-Philippe Guertin and Derek Nowrouzezahrai and Morgan McGuire", "Dynamic Diffuse Global Illumination with Ray-Traced Irradiance Fields", "Journal of Computer Graphics Techniques", "2019", "8", "2", "1--30", "", "https://jcgt.org/published/0008/02/01/"},
	{"temporal", "Jon Hasselgren and Jacob Munkberg and Marco Salvi and Anjul Patney and Aaron Lefohn", "Neural Temporal Adaptive Sampling and Denoising", "Computer Graphics Forum", "2020", "39", "2", "147--155", "10.1111/cgf.13919", ""},
	{"optimizer", "Marcin Andrychowicz and Misha Denil and Sergio Gómez and Matthew W. Hoffman and David Pfau and Tom Schaul and Brendan Shillingford and Nando de Freitas", "Learning to Learn by Gradient Descent by Gradient Descent", "Advances in Neural Information Processing Systems", "2016", "29", "", "", "", "https://proceedings.neurips.cc/paper/2016/hash/fb87582825f9d28a8d42c5e5e5e8b23d-Abstract.html"},
}

func (p paper) link() string {
	if p.url != "" {
		return p.url
	}
	return "https://doi.org/" + p.doi
}

func bibliography() string {
	var b strings.Builder
	b.WriteString(`<h2 id="references">References</h2>
  <p><a href="references.bib" download>Download all references as BibTeX</a></p><ol class="references">`)
	for _, p := range works {
		people := strings.Split(p.authors, " and ")
		authors := people[0]
		if len(people) > 1 {
			authors = strings.Join(people[:len(people)-1], ", ") + " and " + people[len(people)-1]
		}
		fmt.Fprintf(&b, `<li id="ref-%s">%s (%s). <cite><a href="%s">%s</a></cite>. %s`, p.key, html.EscapeString(authors), p.year, p.link(), html.EscapeString(p.title), html.EscapeString(p.venue))
		if p.volume != "" {
			b.WriteString(" " + p.volume)
		}
		if p.issue != "" {
			b.WriteString("(" + p.issue + ")")
		}
		if p.pages != "" {
			b.WriteString(", pp. " + strings.ReplaceAll(p.pages, "--", "–"))
		}
		b.WriteString(".")
		if p.doi != "" {
			fmt.Fprintf(&b, ` <a href="https://doi.org/%s">doi:%s</a>`, p.doi, p.doi)
		}
		if p.key == "nedo" {
			b.WriteString(` · <a href="https://ankachan.github.io/Projects/NeDO/">Project</a> · <a href="https://github.com/zhojyu/nedo">Authors’ code and checkpoints</a>`)
		}
		b.WriteString("</li>\n")
	}
	b.WriteString("</ol>")
	return b.String()
}

func bibtex() []byte {
	var b strings.Builder
	for _, p := range works {
		kind, venue := "article", "journal"
		switch p.key {
		case "nedo":
			kind, venue = "misc", "howpublished"
		case "kajiya", "goral", "svgf", "optimizer":
			kind, venue = "inproceedings", "booktitle"
		}
		fmt.Fprintf(&b, "@%s{%s%s,\n  author = {%s},\n  title = {{%s}},\n  %s = {%s},\n  year = {%s}", kind, p.key, p.year, p.authors, p.title, venue, p.venue, p.year)
		for _, v := range [][2]string{{"volume", p.volume}, {"number", p.issue}, {"pages", p.pages}, {"doi", p.doi}, {"url", p.link()}} {
			if v[1] != "" {
				fmt.Fprintf(&b, ",\n  %s = {%s}", v[0], v[1])
			}
		}
		b.WriteString("\n}\n\n")
	}
	return []byte(b.String())
}
