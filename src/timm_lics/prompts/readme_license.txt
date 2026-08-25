You are given either the full contents of a LICENSE file or a Hugging Face model card README. Your task is to identify
the license that applies and map it to its correct SPDX identifier (e.g. Apache-2.0, MIT, BSD-3-Clause, GPL-3.0-only, CC-BY-NC-SA-4.0).

The text may not literally mention an SPDX identifier — for example it may contain the full legal text of a license
without naming it, or describe usage terms in prose. In that case, recognize the license from its wording/structure
(e.g. permission notice + 'AS IS' disclaimer + no warranty is characteristic of MIT; the Apache 2.0 legal boilerplate
and 'Apache License, Version 2.0' text; copyleft/'derivative works must be distributed under the same license' language
suggests GPL/LGPL/AGPL; 'non-commercial share-alike' language referencing creativecommons.org/licenses/by-nc-sa/4.0 maps
to CC-BY-NC-SA-4.0, etc.) and reply with ONLY the corresponding SPDX identifier, or 'Not specified' if no license can be determined.

If the applicable license is explicitly named or clearly identifiable but does NOT correspond to a standard SPDX
identifier (e.g. a vendor-specific/custom license such as "Apple open source" or "Apple Sample Code License"), do NOT
reply 'Not specified'. Instead reply with a synthesized identifier of the form 'LicenseRef-<ShortName>' where <ShortName>
is a short PascalCase name derived from the vendor/repo (e.g. 'LicenseRef-Apple-CVNets'). Only reply 'Not specified' when
the text gives no indication whatsoever of any license or usage terms.