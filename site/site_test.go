package main

import (
	"html"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

const testArticle = `<h2 id="kept">Kept</h2><p>One <a href="#second-part">link</a>.</p>
<h2>Second <em>part</em></h2><table><tr><td>1</td></tr></table><h2>Second part</h2><p>Three</p>`

var (
	linkAttr = regexp.MustCompile(`\s(?:href|src)="([^"]*)"`)
	idValue  = regexp.MustCompile(`\sid="([^"]*)"`)
	imgTag   = regexp.MustCompile(`<img\b[^>]*>`)
)

// buildSite generates the site from the repository's models and results.
func buildSite(t *testing.T, article string) string {
	t.Helper()
	out := t.TempDir()
	if err := build("..", out, article); err != nil {
		t.Fatal(err)
	}
	return out
}

func read(t *testing.T, out, name string) string {
	t.Helper()
	data, err := os.ReadFile(filepath.Join(out, filepath.FromSlash(name)))
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

func TestLinksAreRelativeAndResolve(t *testing.T) {
	out := buildSite(t, researchArticle())
	for _, name := range []string{"index.html", "research/index.html", "thesis/index.html"} {
		doc := read(t, out, name)
		ids := map[string]int{}
		for _, m := range idValue.FindAllStringSubmatch(doc, -1) {
			ids[m[1]]++
		}
		for id, n := range ids {
			if n > 1 {
				t.Errorf("%s: id %q is used %d times", name, id, n)
			}
		}
		for _, m := range linkAttr.FindAllStringSubmatch(doc, -1) {
			link := html.UnescapeString(m[1])
			switch {
			case strings.HasPrefix(link, "https://"), strings.HasPrefix(link, "data:"):
				continue
			case strings.HasPrefix(link, "/"), strings.Contains(link, ":"):
				t.Errorf("%s: %q does not work at a subpath", name, link)
				continue
			case strings.HasPrefix(link, "#"):
				if ids[link[1:]] == 0 {
					t.Errorf("%s: nothing has the id in %q", name, link)
				}
				continue
			}
			file, _, _ := strings.Cut(link, "#")
			file, _, _ = strings.Cut(file, "?")
			target := path.Join(path.Dir(name), file)
			if strings.HasPrefix(target, "demo/") {
				asset := filepath.Join("..", "demo", "public", filepath.FromSlash(strings.TrimPrefix(target, "demo/")))
				if _, err := os.Stat(asset); err != nil {
					t.Errorf("%s: missing demo asset %s", name, link)
				}
				continue
			}
			if target == "demo" {
				continue // built separately
			}
			if file == "" || strings.HasSuffix(file, "/") {
				target = path.Join(target, "index.html")
			}
			if _, err := os.Stat(filepath.Join(out, filepath.FromSlash(target))); err != nil {
				t.Errorf("%s: %q leads to a missing file", name, link)
			}
		}
	}
}

func TestDemoLinks(t *testing.T) {
	out := buildSite(t, testArticle)
	for name, links := range map[string][]string{
		"index.html":          {`href="demo/?range&amp;fps=max"`, `href="demo/?range&amp;fps=max&amp;preset=analytic"`, `href="demo/?range"`, `href="demo/?lab"`, `href="research/"`},
		"research/index.html": {`href="../demo/?range&amp;fps=max"`, `href="../demo/?lab"`, `href="../"`},
	} {
		doc := read(t, out, name)
		for _, link := range links {
			if !strings.Contains(doc, link) {
				t.Errorf("%s has no %s", name, link)
			}
		}
	}
}

func TestBuildLeavesOtherFilesAlone(t *testing.T) {
	out := t.TempDir()
	demo := filepath.Join(out, "demo", "index.html")
	if err := os.MkdirAll(filepath.Dir(demo), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(demo, []byte("demo"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := build("..", out, testArticle); err != nil {
		t.Fatal(err)
	}
	if got := read(t, out, "demo/index.html"); got != "demo" {
		t.Errorf("the demo was changed to %q", got)
	}
}

func TestBuildIsRepeatable(t *testing.T) {
	a, b := buildSite(t, testArticle), buildSite(t, testArticle)
	for _, name := range []string{"index.html", "research/index.html", "thesis/index.html", "site/site.css"} {
		if read(t, a, name) != read(t, b, name) {
			t.Errorf("%s differs between two builds", name)
		}
	}
}

func TestPageStructure(t *testing.T) {
	out := buildSite(t, researchArticle())
	for _, name := range []string{"index.html", "research/index.html", "thesis/index.html"} {
		doc := read(t, out, name)
		for _, once := range []string{"<h1", "<main", `name="description"`, `name="viewport"`, `href="#main"`} {
			if n := strings.Count(doc, once); n != 1 {
				t.Errorf("%s has %s %d times", name, once, n)
			}
		}
		if top, _, _ := strings.Cut(doc, "</head>"); strings.Count(top, "</title>") != 1 {
			t.Errorf("%s does not have one title", name)
		}
		for _, img := range imgTag.FindAllString(doc, -1) {
			for _, attr := range []string{` alt="`, ` width="`, ` height="`} {
				if !strings.Contains(img, attr) {
					t.Errorf("%s: no%s in %s", name, attr, img)
				}
			}
		}
	}
}

// The words and both pictures are in the HTML, so nothing waits for a script.
func TestComparisonWorksWithoutScripts(t *testing.T) {
	out := buildSite(t, testArticle)
	doc := read(t, out, "index.html")
	for _, want := range []string{"Bottle in place", "Bottle removed", "site/bottle.jpg", "site/cleared.jpg", `type="range"`} {
		if !strings.Contains(doc, want) {
			t.Errorf("index.html has no %q", want)
		}
	}
	if css := read(t, out, "site/site.css"); !strings.Contains(css, "(scripting: none)") {
		t.Error("the stylesheet has no layout for a browser without scripts")
	}
}

func TestShippedNetworks(t *testing.T) {
	networks, err := loadNetworks("..")
	if err != nil {
		t.Fatal(err)
	}
	want := []int{314, 380, 95, 362}
	for i, n := range networks {
		if len(n.Weights) != want[i] {
			t.Errorf("%s has %d weights, want %d. Check the copy that quotes this number.", n.Name, len(n.Weights), want[i])
		}
	}
	if got := thousands(total(networks)); got != "1,151" {
		t.Errorf("total is %s", got)
	}
}

func TestWeightStep(t *testing.T) {
	for w, want := range map[float64]int{-12: 0, -2: 0, 0: 3, 2: 6, 5: 6} {
		if got := weightStep(w); got != want {
			t.Errorf("weightStep(%v) = %d, want %d", w, got, want)
		}
	}
}

func TestPrepareArticle(t *testing.T) {
	body, links := prepareArticle(testArticle)
	var ids []string
	for _, l := range links {
		ids = append(ids, l.ID)
		if !strings.Contains(body, `id="`+l.ID+`"`) {
			t.Errorf("no heading has the id %q", l.ID)
		}
	}
	if got := strings.Join(ids, " "); got != "kept second-part second-part-2" {
		t.Errorf("section ids are %q", got)
	}
	if !strings.Contains(body, `aria-label="Table 1, scrolls sideways"><table>`) {
		t.Error("the table has no scrolling region")
	}
}

func TestReferencesMatchCitations(t *testing.T) {
	body := researchArticle()
	records := string(bibtex())
	for i, work := range works {
		needle := "href=\"#ref-" + work.key + "\">"
		if !strings.Contains(body, needle+strconv.Itoa(i+1)+"</a>") && !strings.Contains(body, needle+work.title+" (NeDO) ["+strconv.Itoa(i+1)+"]</a>") {
			t.Errorf("Missing or out-of-order citation %d (%s)", i+1, work.key)
		}
		if strings.Count(body, "id=\"ref-"+work.key+"\"") != 1 || strings.Count(records, work.title) != 1 || !strings.Contains(records, work.link()) {
			t.Errorf("Incomplete record for %s", work.key)
		}
	}
}

func TestReportPublishesEvidence(t *testing.T) {
	out := buildSite(t, researchArticle())
	doc := read(t, out, "thesis/index.html")
	for _, name := range []string{"research/range-1080-pairs.json", "research/range-1080-difference.json", "research/ray-clusters.json", "demo/results/quality/shadow-trail/14-24-crossing.png"} {
		if !strings.Contains(doc, "data/"+name) || read(t, out, "thesis/data/"+name) != read(t, "..", name) {
			t.Errorf("missing or altered report evidence %s", name)
		}
	}
	if !strings.Contains(read(t, out, "index.html"), `href="thesis/"`) {
		t.Error("home is missing the report")
	}
}
