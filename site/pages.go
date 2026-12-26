package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"maps"
	"strconv"

	"github.com/monstercameron/GoWebFrameWerks/app"
	"github.com/monstercameron/GoWebFrameWerks/css"
	"github.com/monstercameron/GoWebFrameWerks/h"
	"github.com/monstercameron/GoWebFrameWerks/head"
	"github.com/monstercameron/GoWebFrameWerks/i18n"
	"github.com/monstercameron/GoWebFrameWerks/rx"
	"github.com/monstercameron/GoWebFrameWerks/sanitize"

	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

const (
	repository = "https://github.com/monstercameron/nept"
	repoFile   = repository + "/blob/main/"
	// published is used only for the share picture, which has to be a full address.
	published  = "https://monstercameron.github.io/nept/"
	splitStart = 36 // percent, through the middle of the green bottle
)

// page is one document. Up is the relative path back to the site root.
type page struct {
	Path, Up, Title, Description string
	Body                         func(ctx context.Context, up string) h.Node
}

// render returns the HTML documents and their shared stylesheet by file name.
func render(networks []network, article string, doc monograph) (map[string][]byte, error) {
	body, links := prepareArticle(article)
	pages := []page{
		{Path: "index.html", Title: "NePT: rays and " + thousands(total(networks)) + " learned numbers light a shooting range",
			Description: "A WebGPU renderer that traces part of a scene's light each frame and uses four small neural networks to reconstruct the picture. Play it in the browser and read the research.",
			Body:        func(ctx context.Context, up string) h.Node { return home(ctx, networks) }},
		{Path: "thesis/index.html", Up: "../", Title: doc.title + " · NePT", Description: "Paired 1080p GPU measurements, matched images, mathematical analysis and evidence for the full NePT project.", Body: func(ctx context.Context, up string) h.Node { return thesis(ctx, doc) }},
		{Path: "research/index.html", Up: "../", Title: "Learning the light between rays: NePT research",
			Description: "How NePT's small networks correct and extend ray-traced light, how they were trained, what was measured and what the measurements cannot show.",
			Body:        func(ctx context.Context, up string) h.Node { return research(ctx, body, links) }},
	}
	bundle := i18n.NewBundle("en")
	messages, plurals := kit.Catalog("en"), kit.Plurals("en")
	maps.Copy(messages, widgets.Catalog("en"))
	maps.Copy(plurals, widgets.Plurals("en"))
	bundle.AddCatalog("en", i18n.Catalog{Messages: messages, Plurals: plurals})

	// All pages share one sheet.
	sink := css.NewSink(append(design.Globals(), siteCSS()...)...)
	type rendered struct {
		page
		head, body string
	}
	var done []rendered
	for _, p := range pages {
		root, owner := rx.NewRootContext(context.Background())
		ctx := i18n.WithBundle(root, bundle)
		hc := head.NewCollector()
		node := h.Div(pageSheet, h.Data("theme", "dark"),
			head.Title(p.Title), head.Meta("description", p.Description), head.Meta("theme-color", ink),
			head.Property("og:type", "website"), head.Property("og:title", p.Title), head.Property("og:description", p.Description),
			head.Property("og:image", published+"media/range.jpg"), head.Meta("twitter:card", "summary_large_image"),
			widgets.SkipLink(ctx, widgets.SkipLinkOpts{Target: "main", Label: kit.Lit("Skip to content")}),
			bar(ctx, p),
			h.Main(h.ID("main"), h.TabIndex(-1), mainSheet, p.Body(ctx, p.Up)),
			foot(ctx, p.Up))
		html := app.RenderNodeSSR(ctx, node, sink, hc, nil)
		owner.Dispose()
		done = append(done, rendered{p, hc.RenderHTML(), html})
	}
	sheet := []byte(sink.Render() + fontFace + reportCSS)
	script, err := static.ReadFile("static/site.js")
	if err != nil {
		return nil, err
	}
	files := map[string][]byte{"site/site.css": sheet}
	for _, r := range done {
		files[r.Path] = fmt.Appendf(nil, `<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
%s
<link rel="icon" href="data:image/svg+xml,%%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 8 8'%%3E%%3Cpath fill='%%230A0F12' d='M0 0h8v8H0z'/%%3E%%3Cpath fill='%%23FFB23E' d='M2 1h4v6H2z'/%%3E%%3C/svg%%3E">
<link rel="preload" href="%ssite/archivo.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="%ssite/site.css?v=%s">
<script type="module" src="%ssite/site.js?v=%s"></script>
</head>
<body>
%s
</body>
</html>
`, r.head, r.Up, r.Up, version(sheet), r.Up, version(script), r.body)
	}
	return files, nil
}

// version is a short content hash that keeps a cached asset from outliving a
// deployment.
func version(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:5])
}

func bar(ctx context.Context, p page) h.Node {
	onResearch := p.Path == "research/index.html"
	homeHref := p.Up
	if homeHref == "" {
		homeHref = "./"
	}
	current := func(on bool) rx.Getter[bool] { return func(*rx.Track) bool { return on } }
	return widgets.NavBar(ctx, widgets.NavBarOpts{
		Common: kit.Common{ID: "site-bar", Attrs: []h.Item{h.Data("site-bar", "")}},
		Brand:  kit.Lit("NePT"), BrandHref: homeHref, NoMark: true, Label: kit.Lit("Site"),
		Links: []widgets.NavLink{
			{Label: kit.Lit("Report"), Href: p.Up + "thesis/", Current: current(p.Path == "thesis/index.html")},
			{Label: kit.Lit("Research"), Href: p.Up + "research/", Current: current(onResearch)},
			{Label: kit.Lit("Range"), Href: p.Up + "demo/?range&fps=max", Current: current(false)},
			{Label: kit.Lit("Lab"), Href: p.Up + "demo/?lab", Current: current(false)},
			{Label: kit.Lit("GitHub"), Href: repository, Current: current(false)},
		},
	})
}

var noPadding = widgets.PaddingNone

func foot(ctx context.Context, up string) h.Node {
	return h.Div(footerBox, widgets.Footer(ctx, widgets.FooterOpts{
		Common: kit.Common{ID: "site-footer"}, Label: kit.Lit("About this project"), Variant: widgets.FooterPlain, ColumnGap: widgets.GapXL, CellPadding: &noPadding,
		Cells: []widgets.FooterCell{
			{Label: kit.Lit("Project"), Body: footLinks("Source", repository, "Research log", repoFile+"research/DEVLOG.md", "WebGPU log", repoFile+"demo/DEVLOG.md")},
			{Label: kit.Lit("License"), Body: footLinks("MIT for original work", repoFile+"LICENSE")},
			{Label: kit.Lit("Asset terms"), Body: footLinks("Range", repoFile+"demo/public/range/ASSETS_LICENSES.md", "Sponza", repoFile+"demo/public/models/Sponza.md")},
			{Label: kit.Lit("Site written in Go with"), Body: footLinks("GoWebFrameWerks", "https://github.com/monstercameron/GoWebFrameWerks", "GoWebFrameWidgets", "https://github.com/monstercameron/GoWebFrameWidgets")},
		},
		Note: kit.Lit("Third-party models, textures, sounds and the NeDO cloth weights keep their own terms. The MIT license does not cover them."),
	}))
}

// footLinks lists label and address pairs. FooterCell.Links would open full
// addresses in a new tab.
func footLinks(pairs ...string) func(context.Context) h.Node {
	return func(ctx context.Context) h.Node {
		items := []h.Item{footList}
		for i := 0; i < len(pairs); i += 2 {
			items = append(items, h.Li(kit.Link(ctx, kit.LinkOpts{Label: kit.Lit(pairs[i]), Href: pairs[i+1], Target: kit.LinkSelf, Quiet: true, Standalone: true})))
		}
		return h.Ul(items...)
	}
}

func home(ctx context.Context, networks []network) h.Node {
	count := thousands(total(networks))
	return h.Fragment(
		h.Img(heroImage, h.Src("media/range.jpg"), h.Alt("The NePT range from the firing line: two workbenches of bottles, cans and lanterns, hanging targets and banners, and lamplight reflected in a polished concrete floor."),
			h.Width("1920"), h.Height("1080"), h.Attr("fetchpriority", "high")),
		h.Section(heroCopy, h.Aria("labelledby", "title"),
			h.H1(heroTitle, h.ID("title"), h.T("A shooting range lit by rays and "+count+" learned numbers")),
			h.Div(
				h.P(lead, h.T("NePT traces part of the scene’s light in each frame. Four small neural networks fill in between the rays and steady the picture. All of it runs in your browser, on WebGPU.")),
				h.Div(actions,
					kit.Button(ctx, kit.ButtonOpts{Common: kit.Common{ID: "enter", Size: kit.SizeLg}, Label: kit.Lit("Enter the range"), Href: "demo/?range&fps=max", Flat: true}),
					textLink("demo/?range&fps=max&preset=analytic", "Play without inference"), textLink("demo/?range", "30 Hz tour")),
				h.P(paragraph, textLink("thesis/", "Read the final report and evidence")),
				h.P(small, h.T("WebGPU required. Both full-speed modes start with a guided tour. Press U for 30 Hz. Use a keyboard and mouse to play.")))),

		h.Section(section, h.Aria("labelledby", "bottle"),
			opening("bottle", "Take the bottle away and its shadow goes too",
				h.T("NePT stores light at points on the mesh, too far apart to catch the shadow of a bottle. Extra rays look for it, and a 95-number network cleans up what they find. When the bottle goes, the renderer drops the old shadow instead of letting it fade.")),
			compare(ctx)),

		h.Section(section, h.Aria("labelledby", "numbers"),
			opening("numbers", "Everything the lighting networks know",
				h.T("Four networks shape the light in every frame of the range. Together they hold "+count+" numbers, and each square below is one of them. The banners move with a separate cloth network, NeDO.")),
			h.Div(h.Data("networks", ""), networkTable(ctx, networks)),
			weightKey(), h.P(paragraph, textLink("research/#frame-budget", "See what saves time and run the lighting network"))),

		h.Section(h.Aria("labelledby", "lamps"),
			h.Img(bleedImage, h.Src("media/dark.jpg"), h.Alt("The range with every overhead strip dark. Wall lamps, paper lanterns and a lit target leave small warm pools of light."),
				h.Width("1920"), h.Height("1080"), h.Attr("loading", "lazy")),
			h.Div(section,
				opening("lamps", "Cut a circuit and the room follows",
					h.Fragment(h.T("The opening tour cuts twelve overhead circuits one by one. A renderer that reuses light between frames can keep showing lamps that are already off, so NePT stores direct light apart from bounced light. On the pixels each cut affected most, the first frame had already made 97% of the change on average, measured against NePT’s own settled image. "),
						textLink("research/", "Read about the tests"))))),

		h.Section(section, h.Aria("labelledby", "floor"),
			opening("floor", "A still floor should stay still",
				h.T("Reflections built from a few rays per frame shimmer, even when nothing moves. Tracking each surface between frames and changing the ray pattern cut the average frame-to-frame change in a still view by 94%.")),
			h.Figure(figure,
				h.Div(pair,
					h.Div(h.P(crop, h.T("Before")), h.Img(pixel, h.Src("site/floor-before.png"), h.Alt("Lamp and target reflections on the floor, broken into coarse speckles."), h.Width("390"), h.Height("210"), h.Attr("loading", "lazy"))),
					h.Div(h.P(crop, h.T("After")), h.Img(pixel, h.Src("site/floor-after.png"), h.Alt("The same reflections with smoother edges and much finer grain."), h.Width("390"), h.Height("210"), h.Attr("loading", "lazy")))),
				h.Figcaption(caption, h.T("The same 390 by 210 pixels from two 1080p captures, enlarged without smoothing. Materials and contrast changed between the two builds as well, so the filter is not the only difference.")))),

		h.Section(section, h.Aria("labelledby", "play"),
			h.Div(play,
				h.Img(picture, h.Src("media/cloth.jpg"), h.Alt("A blue fabric banner with white chevrons and a cream target banner hanging near a lit overhead strip."), h.Width("1920"), h.Height("1080"), h.Attr("loading", "lazy")),
				h.Div(playCopy,
					h.H2(heading, h.ID("play"), h.T("Try to break it")),
					h.P(paragraph, h.T("Targets swing, bottles shatter, banners move like cloth and lamps switch off. Every change is a test of the lighting.")),
					controls(ctx),
					h.Div(kit.Button(ctx, kit.ButtonOpts{Common: kit.Common{ID: "enter-again", Size: kit.SizeLg}, Label: kit.Lit("Enter the range"), Href: "demo/?range&fps=max", Flat: true}))))),

		h.Section(section, h.Aria("labelledby", "limits"),
			h.Div(aside,
				h.Div(stack,
					h.H2(heading, h.ID("limits"), h.T("What this does not show")),
					h.P(paragraph, h.T("The lab has six scenes and five ways to render them, including a path-traced reference. Use it to check the claims yourself.")),
					kit.Button(ctx, kit.ButtonOpts{Common: kit.Common{ID: "lab", Size: kit.SizeLg}, Label: kit.Lit("Open the lab"), Href: "demo/?lab", Variant: kit.Secondary, Flat: true})),
				h.Ul(limits, h.Role("list"),
					limitItem("The strongest benefit was sharper edges.", "The hand-written filter came close in the image tests and ran slightly faster in both paired tours at the same ray budget."),
					limitItem("Accuracy is measured against NePT itself.", "The reference images trace far more rays but share the renderer’s own lighting approximations. They test reconstruction, not physical correctness."),
					limitItem("The range is the test and the training ground.", "The reflection, shadow and final-image networks learned from camera paths in this one scene and were tested on others in the same scene."),
					limitItem("Browser speed depends on your system.", "The best paired 1080p run reached 99.64 FPS with inference and 102.20 without it. Native timings on one RTX Spark N1X exclude browser presentation and shared simulation.")))),
	)
}

// opening is a section's heading with its paragraph beside it.
func opening(id, title string, text h.Node) h.Node {
	return h.Div(split, h.H2(heading, h.ID(id), h.T(title)), h.P(paragraph, text))
}

func textLink(href, label string) h.Node { return h.A(inline, h.Href(href), h.T(label)) }

func limitItem(claim, detail string) h.Node {
	return h.Li(h.Strong(limit, h.T(claim)), h.P(paragraph, h.T(detail)))
}

// compare is the bottle comparison. The Widgets slider moves the split, and
// site.js also lets the picture itself be dragged.
func compare(ctx context.Context) h.Node {
	size := h.Group(h.Width("1280"), h.Height("720"), h.Attr("loading", "lazy"), h.Attr("draggable", "false"))
	end := h.Data("side", "end")
	return h.Figure(figure, h.Data("compare", ""), splitSheet,
		h.Div(compareStage, h.Data("stage", ""),
			h.P(compareLabel, h.T("Bottle in place")),
			h.P(compareLabel, end, h.T("Bottle removed")),
			h.Img(compareImage, h.Src("site/bottle.jpg"), h.Alt("A green bottle on the workbench, casting a soft shadow across the wood to its left."), size),
			h.Img(compareImage, end, h.Src("site/cleared.jpg"), h.Alt("The same workbench without the green bottle. The wood where its shadow fell is bright again."), size),
			h.Span(compareHandle, h.Aria("hidden", "true"))),
		h.Div(compareSlider, kit.Slider(ctx, kit.SliderOpts{
			Common: kit.Common{ID: "bottle-split"}, Label: kit.Lit("Drag to remove the bottle"), Value: rx.New(float64(splitStart)), ValuePosition: kit.SliderValueHidden})),
		h.Figcaption(caption, h.T("Two captures from the bottle test, eight frames apart. Brightness on the shadowed wood rose from 37.5 to 97.5 on a 0 to 255 scale. A control patch on the same table moved by 1.5.")))
}

func networkTable(ctx context.Context, networks []network) h.Node {
	return widgets.Table(ctx, widgets.TableOpts[network]{
		Common: kit.Common{ID: "networks", AriaLabel: kit.Lit("The four networks")}, Rows: rx.NewEqual(networks, nil), Ruled: true, Stack: true,
		Key: func(n network) string { return n.Name },
		Columns: []widgets.Column[network]{
			{ID: "network", Title: kit.Lit("Network"), RowHeader: true, Value: func(n network) string { return n.Name },
				Cell: func(_ context.Context, n network) h.Node {
					return h.Fragment(h.Span(netName, h.T(n.Name)), h.Span(netJob, h.T(n.Job)))
				}},
			{ID: "weights", Title: kit.Lit("Every weight and bias"), Value: func(n network) string { return "" },
				Cell: func(_ context.Context, n network) h.Node { return weightMap(n) }},
			{ID: "count", Title: kit.Lit("Total"), Numeric: true, Value: func(n network) string { return strconv.Itoa(len(n.Weights)) },
				Cell: func(_ context.Context, n network) h.Node { return h.Span(netCount, h.T(strconv.Itoa(len(n.Weights)))) }},
		},
	})
}

func weightKey() h.Node {
	items := []h.Item{keySwatch, h.ViewBox("0 0 7 0.7"), h.Attr("preserveAspectRatio", "none"), h.Aria("hidden", "true")}
	for i, color := range weightSteps {
		items = append(items, h.Path(h.Fill(color), h.D("M"+strconv.Itoa(i)+" 0h.94v.7h-.94z")))
	}
	return h.Div(keyRow, h.Span(h.T("−2 or less")), h.Svg(items...), h.Span(h.T("2 or more")), h.Span(h.T("Shown in the order the model files store them.")))
}

func controls(ctx context.Context) h.Node {
	key := func(names ...string) func(context.Context) h.Node {
		return func(ctx context.Context) h.Node {
			items := []h.Item{keys}
			for _, n := range names {
				items = append(items, kit.Kbd(ctx, kit.KbdOpts{Keys: n}))
			}
			return h.Span(items...)
		}
	}
	return widgets.Descriptions(ctx, widgets.DescriptionsOpts{Common: kit.Common{ID: "controls"}, Inline: true, Items: []widgets.Description{
		{Term: kit.Lit("Move"), Content: key("W", "A", "S", "D")},
		{Term: kit.Lit("Fire, aim"), Value: kit.Lit("Left click, hold right click")},
		{Term: kit.Lit("Grenade"), Content: key("G")},
		{Term: kit.Lit("Push"), Content: key("T")},
		{Term: kit.Lit("Moon gravity"), Content: key("V")},
		{Term: kit.Lit("Flashlight"), Content: key("L")},
		{Term: kit.Lit("Frame cap"), Content: key("U")},
		{Term: kit.Lit("Frame graph"), Content: key("H")},
		{Term: kit.Lit("Hold tour"), Content: key("I")},
		{Term: kit.Lit("Compare bounce"), Content: key("B")},
		{Term: kit.Lit("Brightness"), Content: key("−", "+", "0")},
	}})
}

func research(ctx context.Context, article string, links []widgets.SectionLink) h.Node {
	nav := widgets.NewSectionNav(ctx, links, widgets.SectionNavOpts{Common: kit.Common{ID: "sections", Attrs: []h.Item{h.Data("article-index", "")}}})
	return h.Fragment(
		h.Header(paperHead,
			h.P(small, h.T("NePT Research  /  Technical report  ·  26 December 2026")),
			h.H1(paperTitle, h.T("Learning the light between rays")),
			h.P(lead, h.T("How much ray tracing can four small networks save? We separate the cost of tracing fewer paths from the image quality gained by learning how to reuse them.")),
			h.Div(actions, textLink("../thesis/", "Final report"), textLink("#frame-budget", "Early results"), textLink("#prior-work", "NeDO and prior work"), textLink("#references", "References"), textLink("references.bib", "BibTeX"))),

		h.Div(paperBody,
			nav.Node(ctx, kit.Lit("On this page")),
			h.Article(h.Attr("class", "article"), h.RawHTML(sanitize.TrustedHTML(article)))),
	)
}
