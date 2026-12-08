// 툴바 아이콘을 누르면 사이드 패널이 열리게 한다
chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(console.error);
