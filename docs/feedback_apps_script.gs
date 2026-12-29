// JobMatch feedback receiver.
// 1. Make a blank Google Sheet. 2. Extensions > Apps Script, paste this file, save.
// 3. Deploy > New deployment > Web app. Execute as: Me. Who has access: Anyone. Deploy.
// 4. Copy the web app URL into the Streamlit secrets as FEEDBACK_URL = "https://script.google.com/..."
// Each event type gets its own tab (Runs, Votes, Overall); new columns are added as they appear.

var TABS = { run: "Runs", vote: "Votes", overall: "Overall" };

function doPost(e) {
  var lock = LockService.getScriptLock();
  lock.waitLock(10000);
  try {
    var data = JSON.parse(e.postData.contents);
    var name = TABS[data.type] || "Other";
    var book = SpreadsheetApp.getActiveSpreadsheet();
    var sheet = book.getSheetByName(name) || book.insertSheet(name);
    var headers = sheet.getLastColumn() > 0
      ? sheet.getRange(1, 1, 1, sheet.getLastColumn()).getValues()[0] : [];
    Object.keys(data).forEach(function (key) {
      if (headers.indexOf(key) === -1) {
        headers.push(key);
        sheet.getRange(1, headers.length).setValue(key);
      }
    });
    sheet.appendRow(headers.map(function (key) {
      var v = data[key];
      return v === undefined || v === null ? "" : (typeof v === "object" ? JSON.stringify(v) : v);
    }));
    return ContentService.createTextOutput(JSON.stringify({ ok: true }))
      .setMimeType(ContentService.MimeType.JSON);
  } finally {
    lock.releaseLock();
  }
}
