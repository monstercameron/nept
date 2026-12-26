package main

import (
	"strconv"

	"github.com/monstercameron/GoWebFrameWerks/css"
	"github.com/monstercameron/GoWebFrameWidgets/ds"
)

// The palette comes from the range itself: the blue-black of the corrugated
// roof, the warm white of the strip lights and the amber of the lanterns. Amber
// marks only what can be pressed, dragged or followed, and the current place.
const (
	ink   = "#0A0F12"
	panel = "#121A1E"
	line  = "#2B373D"
	white = "#F5EFE2"
	soft  = "#D3CEC2"
	muted = "#9AA6A9"
	amber = "#FFB23E"
)

const (
	narrow     = "(width < 48rem)"
	noScripts  = "(scripting: none)"
	textFamily = `"Archivo", "Segoe UI", system-ui, sans-serif`
	// Archivo has a width axis. Expanded is the voice of headings and figures.
	expanded = "font-family: var(--fw-font-display); font-stretch: 118%; font-weight: 580; line-height: 1.06; letter-spacing: -0.022em; text-wrap: balance; "
	gutter   = "padding-inline: clamp(1.125rem, 4vw, 4rem); "
	pageBox  = "box-sizing: border-box; width: 100%; max-width: 96rem; margin-inline: auto; " + gutter
)

// design tunes the Widgets design system. The site has one mode, so light and
// dark hold the same values.
var design = ds.Config{
	Accent: ds.Pair{Light: amber},
	Signal: ds.Pair{Light: amber},
	Fonts:  ds.Fonts{Display: textFamily, Body: textFamily},
	Tokens: []ds.Token{
		{Name: "--fw-bg", Light: ink}, {Name: "--fw-surface", Light: panel}, {Name: "--fw-surface-alt", Light: panel},
		{Name: "--fw-surface-elev", Light: panel}, {Name: "--fw-steel", Light: line}, {Name: "--fw-border", Light: line},
		{Name: "--fw-border-strong", Light: "#5C6C73"}, {Name: "--fw-fg", Light: white}, {Name: "--fw-fg-soft", Light: soft},
		{Name: "--fw-muted", Light: muted}, {Name: "--fw-cyan", Light: amber}, {Name: "--fw-cyan-ink", Light: ink},
		{Name: "--fw-color-scheme", Light: "dark"},
		{Name: "--fw-text-xs", Light: "0.875rem"}, {Name: "--fw-text-sm", Light: "0.9375rem"},
		{Name: "--fw-text-md", Light: "1rem"}, {Name: "--fw-text-base", Light: "1rem"},
		{Name: "--fw-size-page-site", Light: "96rem"}, {Name: "--fw-gutter-site", Light: "clamp(1.125rem, 4vw, 4rem)"},
	},
}

var (
	pageSheet = css.Style(css.Decls("min-height: 100vh; background: var(--fw-bg); color: var(--fw-fg); font-family: var(--fw-font-body); font-size: 1.125rem; line-height: 1.6; overflow-wrap: break-word"))

	mainSheet = css.Style(css.Decls("display: block; outline: none"))

	// Hero. The render fills the width with nothing drawn over it.
	heroImage = css.Style(css.Decls("display: block; width: 100%; height: min(56.25vw, 62vh); object-fit: cover; object-position: 50% 58%; background: var(--fw-surface)"),
		css.Media(narrow, css.Decls("height: auto; aspect-ratio: 4 / 3; object-position: 52% 50%")))
	heroCopy = css.Style(css.Decls(pageBox+"display: grid; grid-template-columns: minmax(0, 7fr) minmax(0, 5fr); gap: 1.5rem clamp(2rem, 5vw, 6rem); padding-block: clamp(1.75rem, 3.4vw, 3.5rem) clamp(4rem, 9vw, 8rem)"),
		css.Media("(width < 60rem)", css.Decls("grid-template-columns: minmax(0, 1fr)")))
	heroTitle = css.Style(css.Decls(expanded + "margin: 0; font-size: clamp(2.125rem, 4.3vw, 4.5rem); line-height: 1.02"))
	lead      = css.Style(css.Decls("margin: 0; max-width: 34em; font-size: clamp(1.125rem, 1.4vw, 1.375rem); line-height: 1.5; color: var(--fw-fg-soft); text-wrap: pretty"))
	actions   = css.Style(css.Decls("display: flex; flex-wrap: wrap; align-items: center; gap: 0.75rem 1.75rem; margin-block: 1.5rem 0.875rem"))
	small     = css.Style(css.Decls("margin: 0; max-width: 42em; font-size: 0.9375rem; line-height: 1.5; color: var(--fw-muted); text-wrap: pretty"))

	// Sections.
	section   = css.Style(css.Decls(pageBox + "padding-block: 0 clamp(5rem, 11vw, 10rem)"))
	split     = css.Style(css.Decls("display: grid; grid-template-columns: minmax(0, 7fr) minmax(0, 5fr); align-items: start; gap: 1rem clamp(2rem, 5vw, 6rem); margin-block-end: clamp(1.75rem, 3vw, 3rem)"), css.Media("(width < 60rem)", css.Decls("grid-template-columns: minmax(0, 1fr)")))
	heading   = css.Style(css.Decls(expanded + "margin: 0; font-size: clamp(1.75rem, 3vw, 3.125rem)"))
	paragraph = css.Style(css.Decls("margin: 0; max-width: 36em; color: var(--fw-fg-soft); text-wrap: pretty"))
	inline    = css.Style(css.Decls("color: var(--fw-fg); text-decoration-line: underline; text-decoration-color: var(--fw-blue); text-decoration-thickness: 0.1em; text-underline-offset: 0.2em"), css.Hover(css.Decls("color: var(--fw-blue)")), ds.FocusRing)
	caption   = css.Style(css.Decls("margin-block-start: 1rem; max-width: 46em; font-size: 0.9375rem; line-height: 1.5; color: var(--fw-muted); text-wrap: pretty"))
	figure    = css.Style(css.Decls("margin: 0; min-width: 0"))
	picture   = css.Style(css.Decls("display: block; width: 100%; height: auto; background: var(--fw-surface)"))

	// Comparison. Both pictures share a grid cell and the second is clipped at
	// --split. Without scripting they sit side by side with their labels.
	splitSheet   = css.Style(css.Decls("--split: " + strconv.Itoa(splitStart) + "%"))
	compareStage = css.Style(css.Decls("display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); row-gap: 0.625rem; touch-action: pan-y; user-select: none; cursor: ew-resize"),
		css.Media(noScripts, css.Decls("column-gap: 1rem; cursor: auto; user-select: auto")))
	compareLabel = css.Style(css.Decls("grid-row: 1; margin: 0; font-size: 1rem; font-weight: 600; line-height: 1.3"),
		css.AttrSel(`[data-side="end"]`, css.Decls("text-align: end")),
		css.Media(noScripts, css.AttrSel(`[data-side="end"]`, css.Decls("text-align: start"))))
	compareImage = css.Style(css.Decls("grid-area: 2 / 1 / 3 / 3; display: block; width: 100%; height: auto; background: var(--fw-surface)"),
		css.AttrSel(`[data-side="end"]`, css.Decls("clip-path: inset(0 0 0 var(--split))")),
		css.Media(noScripts, css.Decls("grid-area: 2 / 1 / 3 / 2"),
			css.AttrSel(`[data-side="end"]`, css.Decls("grid-area: 2 / 2 / 3 / 3; clip-path: none"))))
	compareHandle = css.Style(css.Decls("grid-area: 2 / 1 / 3 / 3; justify-self: start; position: relative; inset-inline-start: calc(var(--split) - 1px); width: 2px; background: var(--fw-blue); pointer-events: none"),
		css.After(css.Decls("content: ''; position: absolute; inset-block-start: 50%; inset-inline-start: 50%; width: 0.75rem; height: 2.75rem; border-radius: 2px; background: var(--fw-blue); transform: translate(-50%, -50%)")),
		css.Media(noScripts, css.Decls("display: none")))
	compareSlider = css.Style(css.Decls("margin-block-start: 0.75rem"), css.Media(noScripts, css.Decls("display: none")))

	// Learned numbers.
	netName     = css.Style(css.Decls("display: block; font-size: 1.375rem; font-stretch: 112%; font-weight: 600; line-height: 1.25"))
	netJob      = css.Style(css.Decls("display: block; max-width: 24em; margin-block-start: 0.375rem; font-size: 1rem; font-weight: 400; line-height: 1.5; color: var(--fw-fg-soft)"))
	netCount    = css.Style(css.Decls("display: block; font-size: clamp(1.75rem, 2.6vw, 2.75rem); font-stretch: 118%; font-weight: 580; line-height: 1; letter-spacing: -0.02em; font-variant-numeric: tabular-nums"))
	weightSheet = css.Style(css.Decls("display: block; width: clamp(18rem, 42vw, 42rem); height: auto; margin-block-start: 0.375rem"), css.Media("(width < 60rem)", css.Decls("width: 100%")))
	keyRow      = css.Style(css.Decls("display: flex; flex-wrap: wrap; align-items: center; gap: 0.5rem 0.875rem; margin-block-start: 1.25rem; font-size: 0.9375rem; color: var(--fw-muted)"))
	keySwatch   = css.Style(css.Decls("display: block; width: 9rem; height: 0.875rem"))

	// Wide photograph with words under it.
	bleedImage = css.Style(css.Decls("display: block; width: 100%; height: min(56.25vw, 86vh); object-fit: cover; background: var(--fw-surface); margin-block-end: clamp(1.75rem, 3vw, 3rem)"),
		css.Media(narrow, css.Decls("height: auto; aspect-ratio: 4 / 3")))

	// The research page opens on a panorama, so the text starts sooner.
	panorama = css.Style(css.Decls("display: block; width: 100%; height: clamp(14rem, 34vw, 52vh); object-fit: cover; object-position: 50% 46%; background: var(--fw-surface)"))

	// Floor crops, shown at twice their size with hard pixels.
	pair  = css.Style(css.Decls("display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem"), css.Media(narrow, css.Decls("grid-template-columns: minmax(0, 1fr)")))
	pixel = css.Style(css.Decls("display: block; width: 100%; height: auto; image-rendering: pixelated; background: var(--fw-surface)"))
	crop  = css.Style(css.Decls("margin: 0 0 0.625rem; font-size: 1rem; font-weight: 600; line-height: 1.3"))

	// Range controls beside the banner photograph.
	play     = css.Style(css.Decls("display: grid; grid-template-columns: minmax(0, 7fr) minmax(0, 5fr); align-items: start; gap: 2rem clamp(2rem, 5vw, 6rem)"), css.Media("(width < 60rem)", css.Decls("grid-template-columns: minmax(0, 1fr)")))
	playCopy = css.Style(css.Decls("display: grid; gap: 1.25rem"))
	keys     = css.Style(css.Decls("display: inline-flex; flex-wrap: wrap; align-items: center; gap: 0.375rem"))

	limits = css.Style(css.Decls("margin: 0; padding: 0; list-style: none; display: grid; gap: 1.75rem"))
	limit  = css.Style(css.Decls("display: block; margin-block-end: 0.25rem; font-size: 1.25rem; font-stretch: 112%; font-weight: 600; line-height: 1.3"))
	aside  = css.Style(css.Decls("display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 7fr); gap: 2rem clamp(2rem, 5vw, 6rem)"), css.Media("(width < 60rem)", css.Decls("grid-template-columns: minmax(0, 1fr)")))
	stack  = css.Style(css.Decls("display: grid; align-content: start; justify-items: start; gap: 1.25rem"))

	// Research page.
	paperHead  = css.Style(css.Decls(pageBox + "display: grid; gap: 1.5rem; padding-block: clamp(3rem, 7vw, 7rem) clamp(2.5rem, 5vw, 5rem)"))
	paperTitle = css.Style(css.Decls(expanded + "margin: 0; max-width: 15em; font-size: clamp(2.375rem, 6vw, 6.25rem); line-height: 1"))
	// It is a block on phones, so the index can stick for the whole article.
	paperBody = css.Style(css.Decls(pageBox+"display: grid; grid-template-columns: 15rem minmax(0, 54rem); gap: 0 clamp(2.5rem, 6vw, 7rem); padding-block: clamp(2.5rem, 5vw, 5rem) clamp(5rem, 11vw, 10rem)"),
		css.Media("(width < 64rem)", css.Decls("display: block")))
	footList  = css.Style(css.Decls("display: flex; flex-wrap: wrap; gap: 0.25rem 1.25rem; margin: 0; padding: 0; list-style: none"))
	footerBox = css.Style(css.Decls(pageBox + "border-block-start: 1px solid var(--fw-border); padding-block: 1.5rem 2.5rem"))
)

// fontFace is written by hand because css.FontFaceDef has no field for the
// range of the width axis.
const fontFace = `@font-face{font-family:"Archivo";src:url("archivo.woff2") format("woff2");font-weight:100 900;font-stretch:62% 125%;font-style:normal;font-display:swap}`

// siteCSS holds what a class cannot reach: the article's own markup and small
// adjustments to Widgets parts.
func siteCSS() []css.GlobalRule {
	base := func(selector, decls string, more ...css.Rule) css.GlobalRule {
		return css.Global(css.LayerBase, selector, append([]css.Rule{css.Decls(decls)}, more...)...)
	}
	over := func(selector, decls string) css.GlobalRule {
		return css.Global(css.LayerBaseState, selector, css.Decls(decls))
	}
	return []css.GlobalRule{
		base("html", "background: "+ink+"; color-scheme: dark; scroll-padding-top: 1.5rem; -webkit-text-size-adjust: 100%"),
		css.GlobalMedia(css.LayerBase, "(prefers-reduced-motion: no-preference)", "html", css.Decls("scroll-behavior: smooth")),
		base("body", "margin: 0"),
		base("::selection", "background: "+amber+"; color: "+ink),

		over("[data-networks] thead tr", "background: transparent"),
		over("[data-networks] :is(th, td):first-child", "padding-inline-start: 0"),
		over("[data-networks] :is(th, td):last-child", "padding-inline-end: 0"),

		// The brand is set wide, like the headings.
		over("[data-site-bar] a[data-brand]", "font-stretch: 125%; font-weight: 700; letter-spacing: -0.01em"),
		// The index stays in view beside a long article and turns into a row.
		over("nav[data-article-index]", "inline-size: 100%; inset-block-start: 2rem; max-block-size: calc(100vh - 4rem); overflow-y: auto; scrollbar-width: thin"),
		css.GlobalMedia(css.LayerBaseState, "(width < 64rem)", "nav[data-article-index]", css.Decls("position: sticky; inset-block-start: 0; z-index: 2; margin-block-end: 2rem; overflow-x: auto; background: var(--fw-bg); border-block-end: 1px solid var(--fw-border); scrollbar-width: none")),
		css.GlobalMedia(css.LayerBaseState, "(width < 64rem)", "[data-article-index] ul", css.Decls("flex-direction: row; white-space: nowrap")),
		css.GlobalMedia(css.LayerBaseState, "(width < 64rem)", "[data-article-index] a", css.Decls("border-inline-start: 0; border-block-end: 2px solid transparent")),
		css.GlobalMedia(css.LayerBaseState, "(width < 64rem)", `[data-article-index] a[aria-current="location"]`, css.Decls("border-block-end-color: var(--fw-blue)")),
		css.GlobalMedia(css.LayerBase, "(width < 64rem)", "html:has([data-article-index])", css.Decls("scroll-padding-top: 5rem")),

		base(".article", "min-width: 0; font-size: 1.125rem; line-height: 1.68; color: var(--fw-fg-soft)"),
		base(".article > * + *", "margin-block-start: 1.25em"),
		base(".article :is(p, ul, ol, dl, blockquote, h2, h3, h4)", "max-width: 38em"),
		base(".article .references li", "margin-block: 1.4rem; font-size: 1rem; overflow-wrap: anywhere"),
		base(".article .references li:target", "background: var(--fw-surface); outline: 2px solid var(--fw-blue); outline-offset: .35rem"),
		base(".article .room-pair", "display: grid; grid-template-columns: repeat(2,minmax(0,1fr)); gap: 1rem; font-variant-numeric: tabular-nums"),
		base(".article .room-pair img", "margin-block-start: 0.5rem; width: 100%"),
		base(".article [data-predictor]", "border-inline-start: 3px solid var(--fw-blue); padding: 1rem 1.25rem; background: var(--fw-surface)"),
		base(".article [data-predictor] input", "display: block; width: 100%; accent-color: var(--fw-blue); margin: 1rem 0"),
		base(".article [data-predictor] output", "font-variant-numeric: tabular-nums; color: var(--fw-blue); font-size: 1.25rem"),
		base(".article p", "margin-block-end: 0; text-wrap: pretty"),
		base(".article h2", expanded+"margin-block: 2.4em 0; color: var(--fw-fg); font-size: clamp(1.625rem, 2.6vw, 2.5rem); max-width: 22em"),
		base(".article > h2:first-child, .article > section:first-child > h2:first-child", "margin-block-start: 0"),
		base(".article h3", "margin-block: 2em 0; color: var(--fw-fg); font-size: 1.375rem; font-stretch: 112%; font-weight: 600; line-height: 1.25; text-wrap: balance"),
		base(".article h4", "margin-block: 1.6em 0; color: var(--fw-fg); font-size: 1.125rem; font-weight: 650; line-height: 1.35"),
		base(".article :is(h2, h3, h4) + *", "margin-block-start: 0.75em"),
		base(".article :is(ul, ol)", "margin-block-end: 0; padding-inline-start: 1.35em"),
		base(".article ul", "list-style: disc"),
		base(".article ol", "list-style: decimal"),
		base(".article li + li", "margin-block-start: 0.5em"),
		base(".article li::marker", "color: var(--fw-muted); font-variant-numeric: tabular-nums"),
		base(".article :is(strong, b, dt)", "color: var(--fw-fg); font-weight: 650"),
		base(".article dd", "margin: 0 0 1em"),
		base(".article a", "color: var(--fw-fg); text-decoration-line: underline; text-decoration-color: var(--fw-blue); text-decoration-thickness: 0.1em; text-underline-offset: 0.2em", css.Hover(css.Decls("color: var(--fw-blue)"))),
		base(".article :is(a, .table-scroll, summary):focus-visible", "outline: 2px solid var(--fw-focus); outline-offset: 3px"),
		base(".article var", "margin-inline: 0.06em 0.12em; font-family: Cambria, Georgia, serif; font-size: 1.06em; font-style: italic; color: var(--fw-fg)"),
		base(".article code", "padding: 0.1em 0.3em; background: var(--fw-surface); font-family: var(--fw-font-code); font-size: 0.875em; overflow-wrap: anywhere"),
		base(".article pre", "margin-block-end: 0; padding: 1.125rem 1.25rem; overflow-x: auto; background: var(--fw-surface); line-height: 1.55"),
		base(".article pre code", "padding: 0; background: none; overflow-wrap: normal"),
		base(".article blockquote", "margin-inline: 0; padding-inline-start: 1.25rem; border-inline-start: 2px solid var(--fw-border-strong)"),
		base(".article figure", "margin: 2.25em 0 0"),
		base(".article :is(img, svg, video)", "display: block; max-width: 100%; height: auto"),
		base(".article figure svg", "width: 100%; max-width: 46rem; overflow: visible"),
		css.GlobalMedia(css.LayerBaseState, narrow, ".article figure svg", css.Decls("font-size: 20px")),
		base(".article :is(figcaption, caption, small)", "color: var(--fw-muted); font-size: 0.9375rem; line-height: 1.5"),
		base(".article figcaption", "max-width: 46em; margin-block-start: 0.75rem"),
		base(".article caption", "box-sizing: border-box; width: min(100%, 100vw - 2.25rem); padding-block-end: 0.75rem; text-align: start"),
		base(".article hr", "margin-block: 3em 0; border: 0; border-block-start: 1px solid var(--fw-border)"),
		base(".article :is(sup, sub)", "line-height: 0"),
		base(".table-scroll", "margin-block-start: 1.75em; overflow-x: auto"),
		base(".article table", "width: 100%; border-collapse: collapse; font-size: 1rem; line-height: 1.4; font-variant-numeric: tabular-nums"),
		css.GlobalMedia(css.LayerBase, narrow, ".article table", css.Decls("min-width: 36rem")),
		base(".article :is(th, td)", "padding: 0.625rem 1.25rem 0.625rem 0; border-block-end: 1px solid var(--fw-border); text-align: start; vertical-align: top"),
		base(".article thead th", "border-block-end-color: var(--fw-border-strong); color: var(--fw-muted); font-size: 0.9375rem; font-weight: 500; vertical-align: bottom"),
		base(".article tbody th", "color: var(--fw-fg); font-weight: 600"),
	}
}
