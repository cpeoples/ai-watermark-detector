//! C2PA soft-binding algorithm registry.
//!
//! A soft binding lets a stripped C2PA manifest be recovered from the media itself, via either
//! an invisible `watermark` or a content `fingerprint`. The `alg` field in a soft-binding
//! assertion is a reverse-DNS identifier from the authoritative C2PA Soft Binding Algorithm
//! List (github.com/c2pa-org/softbinding-algorithm-list). This is a snapshot of that list so
//! we can name the exact algorithm and report whether it is a watermark (an embedded mark) or a
//! fingerprint (a re-linkability hash, not an embedded mark). Refresh by regenerating the table
//! from the upstream JSON; unknown identifiers fall back to the raw string.

/// What a soft binding actually is. A watermark embeds a recoverable mark in the pixels/audio;
/// a fingerprint is a perceptual hash used only to look the asset up, with nothing embedded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoftBindingKind {
    Watermark,
    Fingerprint,
}

impl SoftBindingKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            SoftBindingKind::Watermark => "watermark",
            SoftBindingKind::Fingerprint => "fingerprint",
        }
    }
}

/// Snapshot of the C2PA Soft Binding Algorithm List: `(alg, readable name, kind)`. Matching is
/// exact on the `alg` string (case-insensitive).
const REGISTRY: &[(&str, &str, SoftBindingKind)] = &[
    (
        "com.digimarc.validate.1",
        "Digimarc Validate",
        SoftBindingKind::Watermark,
    ),
    (
        "org.atsc.a336",
        "ATSC watermarking (A/336)",
        SoftBindingKind::Watermark,
    ),
    (
        "io.iscc.v0",
        "ISCC (ISO 24138)",
        SoftBindingKind::Fingerprint,
    ),
    (
        "com.adobe.trustmark.Q",
        "Adobe TrustMark variant Q",
        SoftBindingKind::Watermark,
    ),
    (
        "com.adobe.trustmark.C",
        "Adobe TrustMark variant C",
        SoftBindingKind::Watermark,
    ),
    (
        "com.adobe.icn.dense",
        "Adobe Image Comparator Network (dense)",
        SoftBindingKind::Fingerprint,
    ),
    ("ai.steg.api", "Steg.AI", SoftBindingKind::Watermark),
    (
        "ai.trufo.pawprint.watermark",
        "Trufo PawPrint",
        SoftBindingKind::Watermark,
    ),
    (
        "ai.trufo.pawprint.fingerprint",
        "Trufo PawPrint",
        SoftBindingKind::Fingerprint,
    ),
    (
        "app.overlai.watermark.1",
        "Overlai",
        SoftBindingKind::Watermark,
    ),
    (
        "tv.kinetiq.watercast.48.1",
        "Teletrax Watercast",
        SoftBindingKind::Watermark,
    ),
    (
        "castLabs.watermark.1",
        "castLabs forensic watermark",
        SoftBindingKind::Watermark,
    ),
    (
        "com.adobe.trustmark.P",
        "Adobe TrustMark variant P",
        SoftBindingKind::Watermark,
    ),
    (
        "com.imatag.lamark.v1",
        "IMATAG Lamark",
        SoftBindingKind::Watermark,
    ),
    (
        "com.nagra.nexguard.watermark.1",
        "NAGRA NexGuard",
        SoftBindingKind::Watermark,
    ),
    (
        "com.mentaport.watermark.1",
        "Mentaport",
        SoftBindingKind::Watermark,
    ),
    (
        "com.digicaps.fingerprint.1",
        "DigiCAP",
        SoftBindingKind::Fingerprint,
    ),
    (
        "com.sonicorigin.watermark.1",
        "SonicOrigin",
        SoftBindingKind::Watermark,
    ),
    (
        "com.microsoft.invismark.1",
        "Microsoft InvisMark",
        SoftBindingKind::Watermark,
    ),
    (
        "com.microsoft.wavmark.1",
        "Microsoft WavMark",
        SoftBindingKind::Watermark,
    ),
    (
        "ai.contentlens.image.basewmk",
        "ContentLens image (base)",
        SoftBindingKind::Watermark,
    ),
    (
        "ai.contentlens.image.ensemblewmk",
        "ContentLens image (ensemble)",
        SoftBindingKind::Watermark,
    ),
    (
        "ai.contentlens.image.customwmk",
        "ContentLens image (custom)",
        SoftBindingKind::Watermark,
    ),
    (
        "ai.contentlens.audio.mono",
        "ContentLens audio (mono)",
        SoftBindingKind::Watermark,
    ),
    (
        "ai.contentlens.audio.stereo",
        "ContentLens audio (stereo)",
        SoftBindingKind::Watermark,
    ),
    ("es.lumatrace", "LumaTrace", SoftBindingKind::Watermark),
    (
        "com.markany.watermark.1",
        "MarkAny",
        SoftBindingKind::Watermark,
    ),
    (
        "com.verimatrix.watermark.1",
        "Verimatrix",
        SoftBindingKind::Watermark,
    ),
    (
        "com.writerslogic.zwc-watermark.1",
        "WritersLogic ZWC watermark",
        SoftBindingKind::Watermark,
    ),
    (
        "com.aiwatermark.videoseal.1",
        "Meta VideoSeal (AIWatermark)",
        SoftBindingKind::Watermark,
    ),
    (
        "com.aiwatermark.pixelseal.1",
        "Meta PixelSeal (AIWatermark)",
        SoftBindingKind::Watermark,
    ),
    (
        "com.aiwatermark.audioseal.1",
        "Meta AudioSeal (AIWatermark)",
        SoftBindingKind::Watermark,
    ),
    (
        "eu.sasha.softbinding.v1",
        "SASHA",
        SoftBindingKind::Watermark,
    ),
    (
        "ai.verda.watermark.image.1",
        "VerdaAI image",
        SoftBindingKind::Watermark,
    ),
    (
        "ai.verda.watermark.video.1",
        "VerdaAI video",
        SoftBindingKind::Watermark,
    ),
    (
        "ai.verda.watermark.audio.1",
        "VerdaAI audio",
        SoftBindingKind::Watermark,
    ),
    (
        "com.evixar.eaw.1",
        "Evixar Audio Watermark",
        SoftBindingKind::Watermark,
    ),
    (
        "com.evixar.efp.type3.1",
        "Evixar Fingerprint (type 3)",
        SoftBindingKind::Fingerprint,
    ),
    (
        "com.cognitive-proof.vsrmark.1",
        "VSRMark",
        SoftBindingKind::Watermark,
    ),
    (
        "me.deepmark.audio.vigil.128",
        "DeepMark Vigil",
        SoftBindingKind::Watermark,
    ),
    (
        "com.writerslogic.text-fingerprint.1",
        "WritersLogic text fingerprint",
        SoftBindingKind::Fingerprint,
    ),
    (
        "com.writerslogic.zwc-watermark.2",
        "WritersLogic ZWC watermark v2",
        SoftBindingKind::Watermark,
    ),
    (
        "com.writerslogic.text-structure.1",
        "WritersLogic text-structure fingerprint",
        SoftBindingKind::Fingerprint,
    ),
    (
        "com.writerslogic.text-minhash.1",
        "WritersLogic MinHash fingerprint",
        SoftBindingKind::Fingerprint,
    ),
    (
        "io.blockfact.audio.watermark.32",
        "BlockFact",
        SoftBindingKind::Watermark,
    ),
    (
        "com.doverunner.watermark.1",
        "DoveRunner",
        SoftBindingKind::Watermark,
    ),
    (
        "com.writerslogic.text-watermark-semantic.1",
        "WritersLogic semantic watermark",
        SoftBindingKind::Watermark,
    ),
    (
        "com.joinmonolith.sha256",
        "Monolith SHA-256 fingerprint",
        SoftBindingKind::Fingerprint,
    ),
    (
        "com.museblossom.contentsdefence.1",
        "MuseBlossom Contents Defence",
        SoftBindingKind::Watermark,
    ),
    (
        "me.reconize.videoseal.1",
        "Reconize VideoSeal",
        SoftBindingKind::Watermark,
    ),
    (
        "io.diker.sigi.v1",
        "Sigi (Okeanos)",
        SoftBindingKind::Watermark,
    ),
    (
        "com.adobe.hiermark.A",
        "Adobe HierMark variant A",
        SoftBindingKind::Watermark,
    ),
    (
        "com.adobe.flowmark.A",
        "Adobe FlowMark variant A",
        SoftBindingKind::Watermark,
    ),
];

/// A resolved soft binding: a readable label and whether it is an embedded watermark or a
/// lookup fingerprint. `kind` is `None` when the `alg` is not in the snapshot.
pub struct SoftBinding {
    pub label: String,
    pub kind: Option<SoftBindingKind>,
}

/// Resolve a soft-binding `alg` identifier against the registry snapshot. A registry hit names
/// the algorithm and its kind; an unknown identifier keeps the raw string so new entries still
/// read sensibly without a code change.
pub fn resolve(alg: &str) -> SoftBinding {
    let lower = alg.to_ascii_lowercase();
    if let Some((_, name, kind)) = REGISTRY
        .iter()
        .find(|(id, _, _)| id.to_ascii_lowercase() == lower)
    {
        return SoftBinding {
            label: format!("{name} ({alg}, C2PA {})", kind.as_str()),
            kind: Some(*kind),
        };
    }
    SoftBinding {
        label: format!("{alg} (C2PA-registered soft binding)"),
        kind: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_watermark_is_named_with_kind() {
        let sb = resolve("com.microsoft.invismark.1");
        assert!(sb.label.contains("Microsoft InvisMark"));
        assert_eq!(sb.kind, Some(SoftBindingKind::Watermark));
    }

    #[test]
    fn fingerprint_kind_is_reported() {
        let sb = resolve("io.iscc.v0");
        assert_eq!(sb.kind, Some(SoftBindingKind::Fingerprint));
        assert!(sb.label.contains("fingerprint"));
    }

    #[test]
    fn alg_match_is_case_insensitive() {
        assert_eq!(
            resolve("COM.ADOBE.TRUSTMARK.Q").kind,
            Some(SoftBindingKind::Watermark)
        );
    }

    #[test]
    fn unknown_alg_keeps_raw_identifier() {
        let sb = resolve("io.example.newmark.1");
        assert_eq!(sb.kind, None);
        assert!(sb.label.contains("io.example.newmark.1"));
        assert!(sb.label.contains("C2PA-registered"));
    }
}
