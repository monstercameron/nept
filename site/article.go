package main

import (
	"html"
	"regexp"
	"strconv"
	"strings"

	"github.com/monstercameron/GoWebFrameWidgets/kit"
	"github.com/monstercameron/GoWebFrameWidgets/widgets"
)

var (
	headingTag = regexp.MustCompile(`(?s)<h2\b([^>]*)>(.*?)</h2>`)
	idAttr     = regexp.MustCompile(`\bid\s*=\s*"([^"]*)"`)
	anyTag     = regexp.MustCompile(`<[^>]*>`)
	tableTag   = regexp.MustCompile(`(?s)<table\b.*?</table>`)
	notSlug    = regexp.MustCompile(`[^a-z0-9]+`)
	spaces     = regexp.MustCompile(`\s+`)
)

// prepareArticle returns the trusted article with an ID on every h2 and every
// table in a scrolling region, and the sections for the index beside it.
func prepareArticle(body string) (string, []widgets.SectionLink) {
	var links []widgets.SectionLink
	used := map[string]bool{}
	for _, m := range idAttr.FindAllStringSubmatch(body, -1) {
		used[m[1]] = true
	}
	body = headingTag.ReplaceAllStringFunc(body, func(tag string) string {
		m := headingTag.FindStringSubmatch(tag)
		text := strings.TrimSpace(spaces.ReplaceAllString(html.UnescapeString(anyTag.ReplaceAllString(m[2], "")), " "))
		id := ""
		if have := idAttr.FindStringSubmatch(m[1]); have != nil {
			id = have[1]
		} else {
			base := strings.Trim(notSlug.ReplaceAllString(strings.ToLower(text), "-"), "-")
			if base == "" {
				base = "section"
			}
			id = base
			for n := 2; used[id]; n++ {
				id = base + "-" + strconv.Itoa(n)
			}
			used[id] = true
			tag = `<h2 id="` + id + `"` + m[1] + `>` + m[2] + `</h2>`
		}
		links = append(links, widgets.SectionLink{ID: id, Label: kit.Lit(text)})
		return tag
	})
	n := 0
	body = tableTag.ReplaceAllStringFunc(body, func(table string) string {
		n++
		return `<div class="table-scroll" role="region" tabindex="0" aria-label="Table ` + strconv.Itoa(n) + `, scrolls sideways">` + table + `</div>`
	})
	return body, links
}
