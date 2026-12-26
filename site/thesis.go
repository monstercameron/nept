package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"html"
	"image/png"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/monstercameron/GoWebFrameWerks/h"
	"github.com/monstercameron/GoWebFrameWerks/sanitize"
	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
	"github.com/yuin/goldmark"
	"github.com/yuin/goldmark/extension"
)

type monograph struct {
	title, byline, body string
}

var reportLink = regexp.MustCompile(`(href|src)="([^"]+)"`)

// Keep one Markdown source for GitHub and Pages. Publish cited measurements
// and crops with the article, and point code and archive links back to main.
func loadThesis(root string, files map[string][]byte) (monograph, error) {
	data, err := os.ReadFile(filepath.Join(root, "research", "THESIS.md"))
	if err != nil {
		return monograph{}, err
	}
	parts := strings.SplitN(strings.ReplaceAll(string(data), "\r\n", "\n"), "\n\n", 3)
	if len(parts) != 3 || !strings.HasPrefix(parts[0], "# ") {
		return monograph{}, fmt.Errorf("missing thesis title or byline")
	}
	var buf bytes.Buffer
	if err := goldmark.New(goldmark.WithExtensions(extension.Table)).Convert([]byte(parts[2]), &buf); err != nil {
		return monograph{}, err
	}
	body := reportLink.ReplaceAllStringFunc(buf.String(), func(attr string) string {
		if err != nil {
			return attr
		}
		match := reportLink.FindStringSubmatch(attr)
		href := html.UnescapeString(match[2])
		if strings.HasPrefix(href, "https://") || strings.HasPrefix(href, "#") {
			return attr
		}
		src := path.Join("research", href)
		if !strings.HasPrefix(src, "research/") && !strings.HasPrefix(src, "demo/") && !strings.HasPrefix(src, "site/") {
			err = fmt.Errorf("unexpected thesis link %s", href)
			return attr
		}
		filename := filepath.Join(root, filepath.FromSlash(src))
		var info os.FileInfo
		info, err = os.Stat(filename)
		if err != nil {
			return attr
		}
		if info.IsDir() {
			return `href="` + repository + "/tree/main/" + html.EscapeString(src) + `"`
		}
		if path.Ext(src) != ".json" && match[1] != "src" {
			return `href="` + repoFile + html.EscapeString(src) + `"`
		}
		var asset []byte
		asset, err = os.ReadFile(filename)
		if err != nil {
			return attr
		}
		dest := "data/" + src
		if match[1] == "src" {
			size, e := png.DecodeConfig(bytes.NewReader(asset))
			if e != nil {
				err = e
				return attr
			}
			files["thesis/"+dest] = asset
			return fmt.Sprintf(`src="%s" width="%d" height="%d" loading="lazy"`, html.EscapeString(dest), size.Width, size.Height)
		}
		if !json.Valid(asset) {
			err = fmt.Errorf("invalid evidence JSON %s", src)
			return attr
		}
		files["thesis/"+dest] = asset
		return `href="` + html.EscapeString(dest) + `"`
	})
	if err != nil {
		return monograph{}, err
	}
	files["thesis/references.bib"] = bibtex()
	return monograph{strings.TrimPrefix(parts[0], "# "), parts[1], body + bibliography()}, nil
}

func thesis(ctx context.Context, doc monograph) h.Node {
	body, links := prepareArticle(doc.body)
	nav := widgets.NewSectionNav(ctx, links, widgets.SectionNavOpts{Common: kit.Common{ID: "sections", Attrs: []h.Item{h.Data("article-index", "")}}})
	return h.Fragment(
		h.Header(paperHead,
			h.P(small, h.T(doc.byline)),
			h.H1(paperTitle, h.T(doc.title)),
			h.P(lead, h.T("In our fastest paired 1080p tour, Range 20 ran at 99.64 FPS with inference and 102.20 FPS without it. Where did the speed and image quality come from?")),
			h.Div(actions, textLink("#5-range-20", "Paired results"), textLink("#9-evidence-and-reproducibility", "Evidence"), textLink("#references", "References"), textLink(repoFile+"research/THESIS.md", "Markdown"))),
		h.Div(paperBody, h.Data("report", ""),
			nav.Node(ctx, kit.Lit("Contents")),
			h.Article(h.Attr("class", "article"), h.RawHTML(sanitize.TrustedHTML(body)))))
}

const reportCSS = `
[data-report] td img { width:100%; min-width:10rem }
@media print {
  :has(> [data-report]) > header { margin:0; padding:0 }
  [data-site-bar], [data-article-index], #site-footer, a[href="#main"] {display:none!important}
  [data-report] { display:block!important; margin:0!important; padding:0!important }
  body, body * {color:#111!important; background:transparent!important; box-shadow:none!important}
  .article, .article table {font-size:10pt!important; line-height:1.4!important}
  .article table {min-width:0!important}
  .article tr, .article img {break-inside:avoid}
  .article h2, .article h3 {break-after:avoid}
  .article :is(.table-scroll,pre) {overflow:visible; white-space:normal}
  .article pre code {white-space:pre-wrap}
}`
