/*
 * Assessment slides: the report's tables and plots in the slides of the
 * assessment template (POP by default), as the analysts use them in an
 * assessment, not the whole report.
 *
 * The template .pptx is embedded in the report (<script id="ba-pptx-template">,
 * base64). The export opens it with JSZip and fills its own layouts, so the
 * slides are the template's, not a copy of it:
 *
 *   - the first slide (title), the "We need your help" slide (without its
 *     guidance box) and the last slide (closing) are kept as they are;
 *   - the other template slides (guidance, internal use) are removed;
 *   - new slides are added after the title, on the template layouts:
 *       Background (Title and Content): programming model and traces;
 *       Scalability (Title Only): speedup and efficiency plots;
 *       Efficiency metrics (Section Header), then one slide per efficiency
 *       table of the report (Title Only), as the image of the PNG export,
 *       with what its columns are in the alt text and the speaker notes;
 *       Detailed analysis (Section Header) and Conclusions and suggestions
 *       (Title and Content), empty for the analyst.
 *
 * window.BasicAnalysisAssessmentPptx = {deckBlob, exportPptx}.
 */
(function () {
    "use strict";

    var EMU = 914400;
    var NS = {
        a: "http://schemas.openxmlformats.org/drawingml/2006/main",
        r: "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
        p: "http://schemas.openxmlformats.org/presentationml/2006/main",
        rel: "http://schemas.openxmlformats.org/package/2006/relationships",
        ct: "http://schemas.openxmlformats.org/package/2006/content-types"
    };
    var REL_SLIDE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide";
    var REL_LAYOUT = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout";
    var REL_IMAGE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image";
    var CT_SLIDE = "application/vnd.openxmlformats-officedocument.presentationml.slide+xml";
    var REL_NOTES = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide";
    var REL_NOTES_MASTER = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster";
    var CT_NOTES = "application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml";

    // Content area of the POP template, below the title rule (inches).
    var AREA = {x: 0.92, y: 1.3, w: 11.5, h: 5.45};

    function esc(value) {
        return String(value)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");
    }

    function emu(inches) {
        return Math.round(inches * EMU);
    }

    function parse(text) {
        return new DOMParser().parseFromString(text, "application/xml");
    }

    function serialize(doc) {
        return new XMLSerializer().serializeToString(doc);
    }

    function text(node) {
        var copy = node.cloneNode(true);
        copy.querySelectorAll(".table-csv-toolbar, script, style")
            .forEach(function (n) { n.remove(); });
        return (copy.textContent || "").replace(/\s+/g, " ").trim();
    }

    // ------------------------------------------------------------------
    // Content of the report
    // ------------------------------------------------------------------

    // Views in the order of the tabs, then the drill-downs.
    function orderedViews() {
        var order = [];
        document.querySelectorAll(
            "[data-guided-primary-target], [data-guided-drilldown-target]"
        ).forEach(function (button) {
            var id = button.getAttribute("data-guided-primary-target")
                || button.getAttribute("data-guided-drilldown-target");
            if (order.indexOf(id) < 0) {
                order.push(id);
            }
        });
        return Array.prototype.slice.call(
            document.querySelectorAll("article[data-guided-view-id]")
        ).sort(function (a, b) {
            var ia = order.indexOf(a.dataset.guidedViewId);
            var ib = order.indexOf(b.dataset.guidedViewId);
            return (ia < 0 ? 999 : ia) - (ib < 0 ? 999 : ib);
        });
    }

    // Efficiency table cards, in the order of the views; a table shown in
    // several views (the drill-downs repeat Device and Host) only once.
    function efficiencyCards() {
        var seen = {};
        var cards = [];
        orderedViews().forEach(function (view) {
            view.querySelectorAll("[data-efficiency-export]").forEach(
                function (card) {
                    var table = card.querySelector(".efficiency-table");
                    if (!table) {
                        return;
                    }
                    var key = text(table);
                    if (seen[key]) {
                        return;
                    }
                    seen[key] = true;
                    var th = table.querySelector("th");
                    var viewTitle = view.dataset.guidedViewTitle || "";
                    var tableTitle = th ? text(th) : "";
                    cards.push({
                        card: card,
                        title: tableTitle && tableTitle !== viewTitle
                            ? viewTitle + ": " + tableTitle : viewTitle
                    });
                });
        });
        return cards;
    }

    // Rows {header: value} of a report table found by its CSV name suffix.
    function tableRecords(suffix) {
        if (!window.BasicAnalysisCsv) {
            return [];
        }
        var entry = window.BasicAnalysisCsv.tables().filter(function (e) {
            return e.name.slice(-suffix.length) === suffix;
        })[0];
        if (!entry) {
            return [];
        }
        var rows = window.BasicAnalysisCsv.rows(entry.table);
        var header = rows[0] || [];
        return rows.slice(1).map(function (row) {
            var record = {};
            header.forEach(function (name, i) { record[name] = row[i]; });
            return record;
        });
    }

    function backgroundBullets() {
        var config = tableRecords("trace-configuration");
        var mapping = tableRecords("execution-mapping");
        var bullets = [];
        var models = [];
        config.forEach(function (row) {
            var model = row["Programming model"];
            if (model && models.indexOf(model) < 0) {
                models.push(model);
            }
        });
        bullets.push({level: 0, text: "Customer name and organization: "});
        bullets.push({level: 0, text: "Code and version: "});
        bullets.push({level: 0, text: "Input used for the analysis: "});
        bullets.push({level: 0, text: "Programming model: " + models.join(", ")});
        bullets.push({level: 0, text: "Traces analyzed:"});
        config.forEach(function (row, index) {
            var parts = [];
            Object.keys(row).forEach(function (key) {
                if (["ID", "Trace", "Programming model", "Parallel units"]
                        .indexOf(key) < 0 && row[key] !== "") {
                    parts.push(key + " " + row[key]);
                }
            });
            var map = mapping[index] || {};
            Object.keys(map).forEach(function (key) {
                if (["ID", "Trace"].indexOf(key) < 0 && map[key] !== ""
                        && parts.join().indexOf(key + " ") < 0) {
                    parts.push(key + " " + map[key]);
                }
            });
            bullets.push({level: 1, text: (row.ID ? row.ID + ": " : "")
                + (row.Trace || "") + " (" + parts.join(", ") + ")"});
        });
        bullets.push({level: 0, text: "Software environment (compiler, MPI, libraries): "});
        bullets.push({level: 0, text: "Hardware platform: "});
        bullets.forEach(function (item) { item.size = item.level ? 16 : 20; });
        return bullets;
    }

    // Speedup and efficiency plots of the Scaling view.
    function scalingPlots() {
        var view = document.querySelector(
            'article[data-guided-view-id="computation-scalability"]');
        if (!view) {
            return [];
        }
        return Array.prototype.filter.call(
            view.querySelectorAll(".js-plotly-plot"),
            function (plot) { return plot.data && plot.data.length; }
        ).slice(0, 2);
    }

    // ------------------------------------------------------------------
    // Images
    // ------------------------------------------------------------------

    // PNG bytes and size, read from the IHDR chunk of the PNG header.
    async function blobImage(blob) {
        var bytes = new Uint8Array(await blob.arrayBuffer());
        var view = new DataView(bytes.buffer);
        return {
            bytes: bytes,
            width: view.getUint32(16),
            height: view.getUint32(20),
            scale: 2
        };
    }

    async function plotImage(plot) {
        var width = 700, height = 520;
        var url = await window.Plotly.toImage(
            {data: plot.data, layout: Object.assign({}, plot.layout || {},
                {width: width, height: height})},
            {format: "png", width: width, height: height, scale: 2});
        var blob = await (await fetch(url)).blob();
        return blobImage(blob);
    }

    // Place images side by side in the content area, at most at 1.4 times
    // their size on screen (96 px per inch), top left.
    function placeImages(images) {
        var gap = 0.3;
        var boxW = (AREA.w - gap * (images.length - 1)) / images.length;
        return images.map(function (image, i) {
            var naturalW = image.width / image.scale / 96;
            var naturalH = image.height / image.scale / 96;
            var k = Math.min(boxW / naturalW, AREA.h / naturalH, 1.4);
            return {
                image: image,
                x: AREA.x + i * (boxW + gap),
                y: AREA.y,
                w: naturalW * k,
                h: naturalH * k
            };
        });
    }

    // ------------------------------------------------------------------
    // Slide XML
    // ------------------------------------------------------------------

    function slideXml(shapes) {
        return '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            + '<p:sld xmlns:a="' + NS.a + '" xmlns:r="' + NS.r
            + '" xmlns:p="' + NS.p + '"><p:cSld><p:spTree>'
            + '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/>'
            + '</p:nvGrpSpPr><p:grpSpPr/>' + shapes.join("")
            + '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/>'
            + '</p:clrMapOvr></p:sld>';
    }

    function paragraphs(items) {
        if (!items.length) {
            return '<a:p><a:endParaRPr lang="en-US"/></a:p>';
        }
        return items.map(function (item) {
            return '<a:p>' + (item.level ? '<a:pPr lvl="' + item.level + '"/>' : '')
                + '<a:r><a:rPr lang="en-US"' + (item.size ? ' sz="' + item.size * 100 + '"' : '')
                + ' dirty="0"/><a:t>' + esc(item.text)
                + '</a:t></a:r></a:p>';
        }).join("");
    }

    function placeholder(id, name, ph, items) {
        return '<p:sp><p:nvSpPr><p:cNvPr id="' + id + '" name="' + esc(name)
            + '"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr>' + ph
            + '</p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr><a:normAutofit/>'
            + '</a:bodyPr><a:lstStyle/>' + paragraphs(items) + '</p:txBody></p:sp>';
    }

    function slideNumber(id) {
        return '<p:sp><p:nvSpPr><p:cNvPr id="' + id + '" name="Slide Number"/>'
            + '<p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr>'
            + '<p:ph type="sldNum" sz="quarter" idx="12"/></p:nvPr></p:nvSpPr>'
            + '<p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/><a:p>'
            + '<a:fld id="{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}" type="slidenum">'
            + '<a:rPr lang="en-US"/><a:t>#</a:t></a:fld></a:p></p:txBody></p:sp>';
    }

    // Picture; descr is its alt text.
    function picture(id, rid, place, name, descr) {
        return '<p:pic><p:nvPicPr><p:cNvPr id="' + id + '" name="' + esc(name)
            + '" descr="' + esc(descr || name) + '"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/>'
            + '</p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="'
            + rid + '"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            + '<p:spPr><a:xfrm><a:off x="' + emu(place.x) + '" y="' + emu(place.y)
            + '"/><a:ext cx="' + emu(place.w) + '" cy="' + emu(place.h)
            + '"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            + '</p:spPr></p:pic>';
    }

    // Speaker notes of a slide, on the notes master of the template.
    function notesXml(text) {
        return '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            + '<p:notes xmlns:a="' + NS.a + '" xmlns:r="' + NS.r
            + '" xmlns:p="' + NS.p + '"><p:cSld><p:spTree>'
            + '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/>'
            + '</p:nvGrpSpPr><p:grpSpPr/>'
            + '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image Placeholder 1"/>'
            + '<p:cNvSpPr><a:spLocks noGrp="1" noRot="1" noChangeAspect="1"/>'
            + '</p:cNvSpPr><p:nvPr><p:ph type="sldImg"/></p:nvPr></p:nvSpPr>'
            + '<p:spPr/></p:sp>'
            + '<p:sp><p:nvSpPr><p:cNvPr id="3" name="Notes Placeholder 2"/>'
            + '<p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr>'
            + '<p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr/>'
            + '<p:txBody><a:bodyPr/><a:lstStyle/>'
            + paragraphs(text.split("\n").map(function (line) {
                return {level: 0, text: line};
            }))
            + '</p:txBody></p:sp></p:spTree></p:cSld><p:clrMapOvr>'
            + '<a:masterClrMapping/></p:clrMapOvr></p:notes>';
    }

    // ------------------------------------------------------------------
    // Package
    // ------------------------------------------------------------------

    async function loadTemplate() {
        var holder = document.getElementById("ba-pptx-template");
        if (!holder) {
            throw new Error("this report has no slide template.");
        }
        return window.JSZip.loadAsync(holder.textContent.trim(), {base64: true});
    }

    async function layoutsByName(zip) {
        var layouts = {};
        var names = Object.keys(zip.files).filter(function (name) {
            return /^ppt\/slideLayouts\/slideLayout\d+\.xml$/.test(name);
        });
        for (var i = 0; i < names.length; i += 1) {
            var xml = await zip.file(names[i]).async("string");
            var match = /<p:cSld[^>]*\sname="([^"]*)"/.exec(xml);
            if (match) {
                layouts[match[1]] = names[i].replace("ppt/", "../");
            }
        }
        return layouts;
    }

    function relsPath(part) {
        var slash = part.lastIndexOf("/");
        return part.slice(0, slash) + "/_rels/" + part.slice(slash + 1) + ".rels";
    }

    // Removes a part, its relationships and its content type; returns the
    // targets of its relationships.
    async function removePart(zip, ct, part) {
        var targets = [];
        var rels = zip.file(relsPath(part));
        if (rels) {
            var doc = parse(await rels.async("string"));
            Array.prototype.forEach.call(
                doc.getElementsByTagNameNS(NS.rel, "Relationship"),
                function (rel) { targets.push(rel.getAttribute("Target")); });
            zip.remove(relsPath(part));
        }
        zip.remove(part);
        Array.prototype.slice.call(
            ct.getElementsByTagNameNS(NS.ct, "Override")
        ).forEach(function (override) {
            if (override.getAttribute("PartName") === "/" + part) {
                override.parentNode.removeChild(override);
            }
        });
        return targets;
    }

    async function build() {
        if (typeof window.JSZip === "undefined") {
            throw new Error("the ZIP library could not be loaded.");
        }
        var zip = await loadTemplate();
        var layouts = await layoutsByName(zip);
        ["Title Only", "Title and Content", "Section Header"].forEach(
            function (name) {
                if (!layouts[name]) {
                    throw new Error("the template has no \"" + name + "\" layout.");
                }
            });

        var pres = parse(await zip.file("ppt/presentation.xml").async("string"));
        var presRels = parse(
            await zip.file("ppt/_rels/presentation.xml.rels").async("string"));
        var ct = parse(await zip.file("[Content_Types].xml").async("string"));

        var relById = {};
        Array.prototype.forEach.call(
            presRels.getElementsByTagNameNS(NS.rel, "Relationship"),
            function (rel) { relById[rel.getAttribute("Id")] = rel; });

        var list = pres.getElementsByTagNameNS(NS.p, "sldIdLst")[0];
        var ids = Array.prototype.slice.call(
            list.getElementsByTagNameNS(NS.p, "sldId"));
        var slides = [];
        for (var s = 0; s < ids.length; s += 1) {
            var rid = ids[s].getAttributeNS(NS.r, "id");
            var part = "ppt/" + relById[rid].getAttribute("Target");
            slides.push({
                el: ids[s], rid: rid, part: part,
                xml: await zip.file(part).async("string")
            });
        }

        // Keep the title, "We need your help" and closing slides.
        var help = slides.filter(function (slide) {
            return /We need your help/i.test(slide.xml);
        })[0];
        var keep = [slides[0], help, slides[slides.length - 1]]
            .filter(Boolean);
        for (s = 0; s < slides.length; s += 1) {
            var slide = slides[s];
            if (keep.indexOf(slide) >= 0) {
                continue;
            }
            list.removeChild(slide.el);
            presRels.documentElement.removeChild(relById[slide.rid]);
            var targets = await removePart(zip, ct, slide.part);
            for (var t = 0; t < targets.length; t += 1) {
                if (/notesSlide/.test(targets[t])) {
                    await removePart(zip, ct,
                        "ppt/notesSlides/" + targets[t].split("/").pop());
                }
            }
        }
        if (help) {
            // Without the guidance box ("Why is important?").
            zip.file(help.part, help.xml.replace(
                /<p:sp>(?:(?!<p:sp>)[\s\S])*?Why is important[\s\S]*?<\/p:sp>/g,
                ""));
        }

        // New slides.
        var specs = [];
        specs.push({layout: "Title and Content", title: "Background",
                    bullets: backgroundBullets()});
        var plots = scalingPlots();
        if (plots.length) {
            var plotImages = [];
            for (var p = 0; p < plots.length; p += 1) {
                plotImages.push(await plotImage(plots[p]));
            }
            specs.push({layout: "Title Only", title: "Scalability",
                        images: plotImages, names: ["Speedup", "Efficiency"]});
        }
        specs.push({layout: "Section Header", title: "Efficiency metrics",
                    bullets: []});
        var cards = efficiencyCards();
        for (var c = 0; c < cards.length; c += 1) {
            var blob = await window.BasicAnalysisEfficiencyCardPng(cards[c].card, 2);
            if (blob) {
                // The image is the table as shown in the report; what its
                // columns are goes in the alt text and the speaker notes.
                var columns = window.BasicAnalysisEfficiencyCardColumns
                    ? window.BasicAnalysisEfficiencyCardColumns(cards[c].card)
                    : "";
                specs.push({layout: "Title Only", title: cards[c].title,
                            images: [await blobImage(blob)],
                            names: [cards[c].title],
                            descrs: [cards[c].title + " table."
                                     + (columns ? " " + columns : "")],
                            notes: columns});
            }
        }
        specs.push({layout: "Section Header",
                    title: "Detailed analysis based on eff. metrics", bullets: []});
        specs.push({layout: "Title and Content",
                    title: "Conclusions and suggestions", bullets: []});

        var maxSlide = 0, maxRel = 0, maxId = 255, image = 0, maxNotes = 0;
        Object.keys(zip.files).forEach(function (name) {
            var m = /^ppt\/slides\/slide(\d+)\.xml$/.exec(name);
            if (m) { maxSlide = Math.max(maxSlide, parseInt(m[1], 10)); }
            m = /^ppt\/notesSlides\/notesSlide(\d+)\.xml$/.exec(name);
            if (m) { maxNotes = Math.max(maxNotes, parseInt(m[1], 10)); }
        });
        // Notes master of the template, for the speaker notes.
        var notesMaster = null;
        Array.prototype.forEach.call(
            presRels.getElementsByTagNameNS(NS.rel, "Relationship"),
            function (rel) {
                if (rel.getAttribute("Type") === REL_NOTES_MASTER) {
                    notesMaster = "../" + rel.getAttribute("Target");
                }
            });
        Array.prototype.forEach.call(
            presRels.getElementsByTagNameNS(NS.rel, "Relationship"),
            function (rel) {
                var m = /^rId(\d+)$/.exec(rel.getAttribute("Id"));
                if (m) { maxRel = Math.max(maxRel, parseInt(m[1], 10)); }
            });
        slides.forEach(function (slide) {
            maxId = Math.max(maxId, parseInt(slide.el.getAttribute("id"), 10));
        });
        var before = keep[1] && keep[1] !== keep[0] ? keep[1].el : null;
        if (!before && keep.length > 1) { before = keep[keep.length - 1].el; }

        specs.forEach(function (spec) {
            maxSlide += 1;
            var part = "ppt/slides/slide" + maxSlide + ".xml";
            var rels = ['<Relationship Id="rId1" Type="' + REL_LAYOUT
                + '" Target="' + layouts[spec.layout] + '"/>'];
            var shapes = [];
            if (spec.layout === "Section Header") {
                shapes.push(placeholder(2, "Title", '<p:ph type="title"/>',
                                        [{level: 0, text: spec.title}]));
            } else {
                shapes.push(placeholder(2, "Title", '<p:ph type="title"/>',
                                        [{level: 0, text: spec.title}]));
            }
            if (spec.layout === "Title and Content") {
                shapes.push(placeholder(3, "Content", '<p:ph idx="1"/>',
                                        spec.bullets || []));
            }
            placeImages(spec.images || []).forEach(function (place, i) {
                image += 1;
                var media = "ppt/media/basicanalysis-" + image + ".png";
                zip.file(media, place.image.bytes);
                rels.push('<Relationship Id="rId' + (i + 2) + '" Type="'
                    + REL_IMAGE + '" Target="../media/basicanalysis-' + image
                    + '.png"/>');
                shapes.push(picture(10 + i, "rId" + (i + 2), place,
                                    (spec.names || [])[i] || spec.title,
                                    (spec.descrs || [])[i]));
            });
            if (spec.notes && notesMaster) {
                maxNotes += 1;
                var notesPart = "ppt/notesSlides/notesSlide" + maxNotes + ".xml";
                zip.file(notesPart, notesXml(spec.notes));
                zip.file(relsPath(notesPart),
                    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                    + '<Relationships xmlns="' + NS.rel + '">'
                    + '<Relationship Id="rId1" Type="' + REL_NOTES_MASTER
                    + '" Target="' + notesMaster + '"/>'
                    + '<Relationship Id="rId2" Type="' + REL_SLIDE
                    + '" Target="../slides/slide' + maxSlide + '.xml"/>'
                    + '</Relationships>');
                rels.push('<Relationship Id="rId' + (rels.length + 1)
                    + '" Type="' + REL_NOTES + '" Target="../notesSlides/notesSlide'
                    + maxNotes + '.xml"/>');
                var notesOverride = ct.createElementNS(NS.ct, "Override");
                notesOverride.setAttribute("PartName", "/" + notesPart);
                notesOverride.setAttribute("ContentType", CT_NOTES);
                ct.documentElement.appendChild(notesOverride);
            }
            shapes.push(slideNumber(4));
            zip.file(part, slideXml(shapes));
            zip.file(relsPath(part),
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                + '<Relationships xmlns="' + NS.rel + '">' + rels.join("")
                + '</Relationships>');

            var override = ct.createElementNS(NS.ct, "Override");
            override.setAttribute("PartName", "/" + part);
            override.setAttribute("ContentType", CT_SLIDE);
            ct.documentElement.appendChild(override);

            maxRel += 1;
            var rel = presRels.createElementNS(NS.rel, "Relationship");
            rel.setAttribute("Id", "rId" + maxRel);
            rel.setAttribute("Type", REL_SLIDE);
            rel.setAttribute("Target", "slides/slide" + maxSlide + ".xml");
            presRels.documentElement.appendChild(rel);

            maxId += 1;
            var sldId = pres.createElementNS(NS.p, "p:sldId");
            sldId.setAttribute("id", String(maxId));
            sldId.setAttributeNS(NS.r, "r:id", "rId" + maxRel);
            list.insertBefore(sldId, before);
        });

        zip.file("ppt/presentation.xml", serialize(pres));
        zip.file("ppt/_rels/presentation.xml.rels", serialize(presRels));
        zip.file("[Content_Types].xml", serialize(ct));
        return zip;
    }

    // The deck as a Blob, without folder entries in the ZIP (some cloud
    // services fail to open files that have them).
    async function deckBlob() {
        var zip = await build();
        var out = new window.JSZip();
        var names = Object.keys(zip.files).filter(function (name) {
            return !zip.files[name].dir;
        });
        for (var i = 0; i < names.length; i += 1) {
            out.file(names[i], await zip.files[names[i]].async("uint8array"),
                     {createFolders: false});
        }
        return out.generateAsync({
            type: "blob", compression: "DEFLATE",
            mimeType: "application/vnd.openxmlformats-officedocument."
                + "presentationml.presentation"
        });
    }

    async function exportPptx() {
        var blob = await deckBlob();
        var url = URL.createObjectURL(blob);
        var link = document.createElement("a");
        link.href = url;
        link.download = "basicanalysis-assessment-slides.pptx";
        document.body.appendChild(link);
        link.click();
        link.remove();
        window.setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    }

    window.BasicAnalysisAssessmentPptx = {deckBlob: deckBlob, exportPptx: exportPptx};
})();
