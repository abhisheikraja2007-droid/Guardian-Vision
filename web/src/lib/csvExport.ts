import type { IncidentRecord } from "@/lib/incidents";

export function escapeCsvCell(value: unknown): string {
  if (value === null || value === undefined) {
    return "";
  }
  const str = String(value);
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function formatIncidentsCsv(incidents: IncidentRecord[]): string {
  const headers = [
    "Incident ID",
    "Timestamp (UTC)",
    "Risk Level",
    "Crowd Count",
    "Threshold",
    "Source Mode",
    "Operator Name",
    "Operator Email",
    "ROI",
    "Notes",
  ];
  const rows = incidents.map((item) => {
    const roiText = item.roi
      ? `${item.roi.xMin},${item.roi.yMin},${item.roi.xMax},${item.roi.yMax}`
      : "";
    return [
      item.id,
      item.createdAt,
      item.level,
      item.count,
      item.threshold,
      item.mode,
      item.operatorName,
      item.operatorEmail,
      roiText,
      item.notes,
    ]
      .map(escapeCsvCell)
      .join(",");
  });
  return [headers.map(escapeCsvCell).join(","), ...rows].join("\r\n");
}

export function buildCsvFilename(date = new Date()): string {
  const yyyy = date.getUTCFullYear();
  const mm = String(date.getUTCMonth() + 1).padStart(2, "0");
  const dd = String(date.getUTCDate()).padStart(2, "0");
  return `guardian-vision-incidents-${yyyy}-${mm}-${dd}.csv`;
}
