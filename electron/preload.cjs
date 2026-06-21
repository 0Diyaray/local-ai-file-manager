const { contextBridge } = require("electron");

contextBridge.exposeInMainWorld("desktop", {
  // Future-safe namespace for IPC APIs.
  ping: () => "pong",
});

