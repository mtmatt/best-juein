import Cocoa
import InputMethodKit

// The input method's process: register the IMK server under the connection
// name from Info.plist, start the ranking daemon if it is not running, and
// serve key events until the system stops the input method.
let connectionName = Bundle.main.infoDictionary?["InputMethodConnectionName"] as? String
    ?? "org.bestjuein.inputmethod.Shouma_Connection"
guard let server = IMKServer(name: connectionName, bundleIdentifier: Bundle.main.bundleIdentifier)
else {
    NSLog("首碼注音: could not start the IMK server \(connectionName)")
    exit(1)
}
EngineClient.shared.startServerIfNeeded()
withExtendedLifetime(server) {
    NSApplication.shared.run()
}
